use std::fs;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

use crate::board::{Board, CELL_COUNT, DIRECTIONS, MoveError, Player, SIZE, Square};
use crate::search::threats::{REGION_MASKS, THREAT_KINDS, THREAT_REGIONS, ThreatTable};
#[cfg(target_arch = "x86_64")]
mod avx;
mod point;
mod pt;

const WINDOW_SIZE: usize = 6;
// Each diagonal direction has SIZE² interior starts and 2*SIZE-1 boundary
// starts per step of padding. Rows and columns have SIZE boundary starts.
pub const VALUE_WINDOW_COUNT: usize = 4 * CELL_COUNT + 2 * (WINDOW_SIZE - 1) * (3 * SIZE - 1);
pub const DEFAULT_VALUE_PATH: &str = "models/rapfi-distilled-value.bin";
const PATTERNS: usize = 4_usize.pow(WINDOW_SIZE as u32);
const ACCUMULATOR: usize = 128;
const REGIONS: usize = THREAT_REGIONS;
const REGION_WIDTH: usize = 8;
const GLOBAL_WIDTH: usize = ACCUMULATOR - REGIONS * REGION_WIDTH;
const GROUPED_EMBEDDING: usize = GLOBAL_WIDTH + REGION_WIDTH;
const HIDDEN: usize = 32;
const OUTPUTS: usize = 3;
const FORMAT: [u32; 7] = [
    1,
    SIZE as u32,
    WINDOW_SIZE as u32,
    PATTERNS as u32,
    ACCUMULATOR as u32,
    HIDDEN as u32,
    OUTPUTS as u32,
];
const WEIGHT_COUNT: usize = PATTERNS * ACCUMULATOR
    + ACCUMULATOR
    + HIDDEN * ACCUMULATOR
    + HIDDEN
    + OUTPUTS * HIDDEN
    + OUTPUTS;

type Accumulators = [[f32; ACCUMULATOR]; 2];

struct Window {
    cells: [Option<Square>; WINDOW_SIZE],
    border_code: usize,
    region: usize,
}

#[derive(Clone, Copy)]
struct WindowLink {
    window: usize,
    place: usize,
}

struct Features {
    windows: Vec<Window>,
    links: [Vec<WindowLink>; CELL_COUNT],
    python_order: [usize; VALUE_WINDOW_COUNT],
}

fn features() -> &'static Features {
    static FEATURES: OnceLock<Features> = OnceLock::new();
    FEATURES.get_or_init(|| {
        let mut features = Features {
            windows: Vec::new(),
            links: std::array::from_fn(|_| Vec::new()),
            python_order: [0; VALUE_WINDOW_COUNT],
        };
        let mut ordering = Vec::new();
        let padding = WINDOW_SIZE as isize - 1;
        for (dr, dc) in DIRECTIONS {
            for row in -padding..SIZE as isize + padding {
                for col in -padding..SIZE as isize + padding {
                    let cells = std::array::from_fn(|step| {
                        Square::new(
                            (row + step as isize * dr) as usize,
                            (col + step as isize * dc) as usize,
                        )
                    });
                    if cells.iter().all(Option::is_none) {
                        continue;
                    }
                    let window = features.windows.len();
                    ordering.push(((row, col, dr, dc), window));
                    let mut border_code = 0;
                    for (step, cell) in cells.iter().enumerate() {
                        let place = 1 << (2 * step);
                        match cell {
                            Some(square) => {
                                features.links[square.row() * SIZE + square.col()]
                                    .push(WindowLink { window, place });
                            }
                            None => border_code += 3 * place,
                        }
                    }
                    let mut count = 0;
                    let mut row_sum = 0;
                    let mut col_sum = 0;
                    for square in cells.iter().flatten() {
                        count += 1;
                        row_sum += square.row();
                        col_sum += square.col();
                    }
                    let bucket = |sum: usize| {
                        usize::from(2 * sum >= 7 * count) + usize::from(2 * sum > 17 * count)
                    };
                    let region = 3 * bucket(row_sum) + bucket(col_sum);
                    features.windows.push(Window {
                        cells,
                        border_code,
                        region,
                    });
                }
            }
        }
        assert_eq!(ordering.len(), VALUE_WINDOW_COUNT);
        // The batched Python encoder orders starts lexicographically by row, col, dr, dc.
        ordering.sort_unstable_by_key(|&(key, _)| key);
        for (position, (_, window)) in ordering.into_iter().enumerate() {
            features.python_order[window] = position;
        }
        features
    })
}

/// Incremental sparse codes in the same order as the Python Value features.
pub struct ValueCodes([i32; VALUE_WINDOW_COUNT]);

impl Default for ValueCodes {
    fn default() -> Self {
        let features = features();
        let mut codes = [0; VALUE_WINDOW_COUNT];
        for (window, &index) in features.windows.iter().zip(&features.python_order) {
            codes[index] = window.border_code as i32;
        }
        Self(codes)
    }
}

impl ValueCodes {
    pub fn change(&mut self, square: Square, player: Player, placed: bool) {
        let digit = player_digits(player)[0] as i32;
        let delta = if placed { digit } else { -digit };
        let features = features();
        for link in &features.links[square.row() * SIZE + square.col()] {
            self.0[features.python_order[link.window]] += delta * link.place as i32;
        }
    }

    pub fn for_player(&self, player: Player) -> [i32; VALUE_WINDOW_COUNT] {
        match player {
            Player::Black => self.0,
            Player::White => self
                .0
                .map(|code| ((code & 0x555) << 1) | ((code & 0xaaa) >> 1)),
        }
    }
}

fn player_digits(player: Player) -> [usize; 2] {
    match player {
        Player::Black => [1, 2],
        Player::White => [2, 1],
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wdl {
    pub win: f32,
    pub draw: f32,
    pub loss: f32,
}

pub struct ValueModel {
    embedding: Embedding,
    threat_weights: Option<[[f32; GROUPED_EMBEDDING]; THREAT_KINDS]>,
    accumulator_bias: [f32; ACCUMULATOR],
    hidden_weight: [[f32; HIDDEN]; ACCUMULATOR],
    hidden_bias: [f32; HIDDEN],
    output_weight: [[f32; HIDDEN]; OUTPUTS],
    output_bias: [f32; OUTPUTS],
    #[cfg(target_arch = "x86_64")]
    use_avx: bool,
}

enum Embedding {
    Global(Vec<[f32; ACCUMULATOR]>),
    Regional(Vec<[f32; GROUPED_EMBEDDING]>),
    Point(Vec<point::Weight>),
}

impl Embedding {
    fn add(&self, sum: &mut [f64; ACCUMULATOR], code: usize, region: usize) {
        match self {
            Self::Global(rows) => {
                for (slot, weight) in sum.iter_mut().zip(rows[code]) {
                    *slot += f64::from(weight);
                }
            }
            Self::Regional(rows) => {
                let (global, regions) = sum.split_at_mut(GLOBAL_WIDTH);
                let start = region * REGION_WIDTH;
                for (slot, weight) in global
                    .iter_mut()
                    .chain(&mut regions[start..start + REGION_WIDTH])
                    .zip(rows[code])
                {
                    *slot += f64::from(weight);
                }
            }
            Self::Point(_) => unreachable!("point Value has its own accumulator"),
        }
    }

    fn change(&self, sum: &mut [f32; ACCUMULATOR], old: usize, new: usize, region: usize) {
        match self {
            Self::Global(rows) => {
                for ((slot, old), new) in sum.iter_mut().zip(&rows[old]).zip(&rows[new]) {
                    *slot += new - old;
                }
            }
            Self::Regional(rows) => {
                let (global, regions) = sum.split_at_mut(GLOBAL_WIDTH);
                let start = region * REGION_WIDTH;
                for ((slot, old), new) in global
                    .iter_mut()
                    .chain(&mut regions[start..start + REGION_WIDTH])
                    .zip(&rows[old])
                    .zip(&rows[new])
                {
                    *slot += new - old;
                }
            }
            Self::Point(_) => unreachable!("point Value has its own accumulator"),
        }
    }
}

impl ValueModel {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.starts_with(b"PK\x03\x04") {
            return pt::load(bytes);
        }
        let header_size = 4 + 4 * FORMAT.len();
        if bytes.len() < header_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incorrect Value file size",
            ));
        }
        let format: Vec<_> = bytes[4..header_size]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let is_point = format[0] == 4;
        let supported = if is_point {
            format[1..]
                == [
                    SIZE as u32,
                    9,
                    point::PATTERNS as u32,
                    point::WIDTH as u32,
                    HIDDEN as u32,
                    OUTPUTS as u32,
                ]
        } else {
            matches!(format[0], 1..=3) && format[1..] == FORMAT[1..]
        };
        if bytes[..4] != *b"GOMV" || !supported {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported Value format",
            ));
        }
        let grouped = matches!(format[0], 2 | 3);
        let has_threats = format[0] == 3;
        let point_bytes = if is_point {
            2 * point::CHANNELS * point::PATTERNS
        } else {
            0
        };
        let width = if is_point { point::WIDTH } else { ACCUMULATOR };
        let count = if is_point {
            width * (1 + HIDDEN) + HIDDEN + OUTPUTS * HIDDEN + OUTPUTS
        } else if grouped {
            WEIGHT_COUNT - PATTERNS * (ACCUMULATOR - GROUPED_EMBEDDING)
        } else {
            WEIGHT_COUNT
        } + usize::from(has_threats) * THREAT_KINDS * GROUPED_EMBEDDING;
        if bytes.len() != header_size + point_bytes + 4 * count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incorrect Value file size",
            ));
        }

        let mut weights = bytes[header_size + point_bytes..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes);
        if weights.clone().any(|weight| !weight.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-finite Value weight",
            ));
        }
        let mut take = || weights.next().expect("weight count validated");
        let embedding = if is_point {
            let mut points = bytes[header_size..header_size + point_bytes]
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes);
            Embedding::Point(
                (0..point::PATTERNS)
                    .map(|_| std::array::from_fn(|_| points.next().unwrap()))
                    .collect(),
            )
        } else if grouped {
            Embedding::Regional(
                (0..PATTERNS)
                    .map(|_| std::array::from_fn(|_| take()))
                    .collect(),
            )
        } else {
            Embedding::Global(
                (0..PATTERNS)
                    .map(|_| std::array::from_fn(|_| take()))
                    .collect(),
            )
        };
        let take_row = |next: &mut dyn FnMut() -> f32| -> [f32; ACCUMULATOR] {
            let mut row = [0.0; ACCUMULATOR];
            row[..width].fill_with(next);
            row
        };
        let threat_weights =
            has_threats.then(|| std::array::from_fn(|_| std::array::from_fn(|_| take())));
        let accumulator_bias = take_row(&mut take);
        let mut hidden_weight = [[0.0; HIDDEN]; ACCUMULATOR];
        // The file stores one row per output; transpose once to update adjacent output lanes together.
        for row in 0..HIDDEN {
            for column in &mut hidden_weight[..width] {
                column[row] = take();
            }
        }
        Ok(Self {
            embedding,
            threat_weights,
            accumulator_bias,
            hidden_weight,
            hidden_bias: std::array::from_fn(|_| take()),
            output_weight: std::array::from_fn(|_| std::array::from_fn(|_| take())),
            output_bias: std::array::from_fn(|_| take()),
            #[cfg(target_arch = "x86_64")]
            use_avx: std::is_x86_feature_detected!("avx"),
        })
    }

    /// Compute WDL from scratch in the current player's perspective.
    pub fn evaluate(&self, board: &Board) -> Wdl {
        if matches!(self.embedding, Embedding::Point(_)) {
            return self.position(board.clone()).evaluate();
        }
        let threats = self
            .threat_weights
            .as_ref()
            .map(|_| ThreatTable::new(board));
        let (_, sums) = self.rebuild(board, threats.as_ref());
        self.predict(&sums[board.to_move() as usize])
    }

    /// Create an incremental position that owns its board.
    pub fn position(&self, board: Board) -> ValuePosition<'_> {
        let threats = self
            .threat_weights
            .as_ref()
            .map(|_| Box::new(ThreatTable::new(&board)));
        self.make_position(board, threats, None)
    }

    pub(crate) fn position_with_threats(
        &self,
        board: Board,
        threats: &ThreatTable,
    ) -> ValuePosition<'_> {
        self.make_position(board, None, Some(threats))
    }

    fn make_position(
        &self,
        board: Board,
        threats: Option<Box<ThreatTable>>,
        shared_threats: Option<&ThreatTable>,
    ) -> ValuePosition<'_> {
        let (codes, sums, points) = match &self.embedding {
            Embedding::Point(weights) => (
                Vec::new(),
                [[0.0; ACCUMULATOR]; 2],
                Some(Box::new(point::PointState::new(&board, weights))),
            ),
            _ => {
                let (codes, sums) = self.rebuild(&board, shared_threats.or(threats.as_deref()));
                (codes, sums, None)
            }
        };
        ValuePosition {
            model: self,
            board,
            codes,
            sums,
            history: Vec::new(),
            threats,
            points,
            point_plies: 0,
        }
    }

    fn rebuild(
        &self,
        board: &Board,
        threats: Option<&ThreatTable>,
    ) -> (Vec<[usize; 2]>, Accumulators) {
        // Centered exports fold the empty-board offset into the bias. Add the
        // many window contributions in f64 to avoid cancelling that offset
        // repeatedly in f32 before starting the incremental search.
        let mut sums = [self.accumulator_bias.map(f64::from); 2];
        let codes = features()
            .windows
            .iter()
            .map(|window| {
                let mut codes = [window.border_code; 2];
                for (step, &cell) in window.cells.iter().enumerate() {
                    if let Some(player) = cell.and_then(|square| board.stone_at(square)) {
                        for (code, digit) in codes.iter_mut().zip(player_digits(player)) {
                            *code += digit << (2 * step);
                        }
                    }
                }
                for (sum, code) in sums.iter_mut().zip(codes) {
                    self.embedding.add(sum, code, window.region);
                }
                codes
            })
            .collect();
        if let Some(weights) = &self.threat_weights {
            let threats = threats.expect("threat Value requires the table");
            for (player, sum) in [Player::Black, Player::White].into_iter().zip(&mut sums) {
                for (index, count) in threats.feature_counts(player).into_iter().enumerate() {
                    if count != 0 {
                        let region = index / THREAT_KINDS;
                        let weight = &weights[index % THREAT_KINDS];
                        for (slot, &value) in regional_slots(sum, region).zip(weight) {
                            *slot += f64::from(count) * f64::from(value);
                        }
                    }
                }
            }
        }
        (codes, sums.map(|row| row.map(|value| value as f32)))
    }

    fn hidden_sum(&self, input: &[f32]) -> [f32; HIDDEN] {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx {
            // AVX support was detected when the immutable model was loaded.
            return unsafe { avx::hidden(input, &self.hidden_weight) };
        }
        let mut hidden = [-0.0; HIDDEN];
        for (weights, &value) in self.hidden_weight.iter().zip(input) {
            for (total, weight) in hidden.iter_mut().zip(weights) {
                *total += weight * value;
            }
        }
        hidden
    }

    fn predict<const WIDTH: usize>(&self, sum: &[f32; WIDTH]) -> Wdl {
        let input = sum.map(|value| value.clamp(0.0, 1.0));
        let mut hidden = self.hidden_sum(&input);
        for (value, bias) in hidden.iter_mut().zip(self.hidden_bias) {
            *value = (*value + bias).clamp(0.0, 1.0);
        }
        let logits = dense(&self.output_weight, &self.output_bias, &hidden);
        let max_logit = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let weights = logits.map(|logit| (logit - max_logit).exp());
        let normalizer: f32 = weights.iter().sum();
        let [win, draw, loss] = weights.map(|weight| weight / normalizer);
        Wdl { win, draw, loss }
    }
}

fn regional_slots<T>(sum: &mut [T; ACCUMULATOR], region: usize) -> impl Iterator<Item = &mut T> {
    let (global, regions) = sum.split_at_mut(GLOBAL_WIDTH);
    let start = region * REGION_WIDTH;
    global
        .iter_mut()
        .chain(&mut regions[start..start + REGION_WIDTH])
}

fn place_and_update_threats(
    threats: &mut ThreatTable,
    weights: Option<&[[f32; GROUPED_EMBEDDING]; THREAT_KINDS]>,
    sums: &mut Accumulators,
    square: Square,
    player: Player,
) {
    let before = weights.map(|_| threats.feature_bits(Player::Black));
    threats.change(square, player, true);
    if let (Some(weights), Some(before)) = (weights, before) {
        let after = threats.feature_bits(Player::Black);
        for (kind, (before, after)) in before.into_iter().zip(after).enumerate() {
            if before == after {
                continue;
            }
            let added = after & !before;
            let removed = before & !after;
            for (region, mask) in REGION_MASKS.into_iter().enumerate() {
                let delta =
                    (added & mask).count_ones() as i32 - (removed & mask).count_ones() as i32;
                if delta != 0 {
                    for (sum, weight) in sums.iter_mut().zip([&weights[kind], &weights[kind ^ 2]]) {
                        for (slot, &value) in regional_slots(sum, region).zip(weight) {
                            *slot += delta as f32 * value;
                        }
                    }
                }
            }
        }
    }
}

fn dense<const IN: usize, const OUT: usize>(
    weights: &[[f32; IN]; OUT],
    bias: &[f32; OUT],
    input: &[f32; IN],
) -> [f32; OUT] {
    std::array::from_fn(|row| {
        bias[row]
            + weights[row]
                .iter()
                .zip(input)
                .map(|(w, x)| w * x)
                .sum::<f32>()
    })
}

pub struct ValuePosition<'model> {
    model: &'model ValueModel,
    board: Board,
    codes: Vec<[usize; 2]>,
    sums: Accumulators,
    history: Vec<Accumulators>,
    threats: Option<Box<ThreatTable>>,
    points: Option<Box<point::PointState>>,
    point_plies: usize,
}

impl ValuePosition<'_> {
    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn evaluate(&self) -> Wdl {
        let player = self.board.to_move();
        if let Some(points) = &self.points {
            return self
                .model
                .predict(&points.accumulator(player, &self.model.accumulator_bias));
        }
        self.model.predict(&self.sums[player as usize])
    }

    pub fn play(&mut self, square: Square) -> Result<(), MoveError> {
        let player = self.play_base(square)?;
        if let Some(threats) = &mut self.threats {
            place_and_update_threats(
                threats,
                self.model.threat_weights.as_ref(),
                &mut self.sums,
                square,
                player,
            );
        }
        Ok(())
    }

    pub(crate) fn play_with_threats(
        &mut self,
        square: Square,
        threats: &mut ThreatTable,
    ) -> Result<(), MoveError> {
        let player = self.play_base(square)?;
        place_and_update_threats(
            threats,
            self.model.threat_weights.as_ref(),
            &mut self.sums,
            square,
            player,
        );
        Ok(())
    }

    fn play_base(&mut self, square: Square) -> Result<Player, MoveError> {
        let player = self.board.to_move();
        self.board.play(square)?;
        if let (Some(points), Embedding::Point(weights)) = (&mut self.points, &self.model.embedding)
        {
            points.change(&self.board, weights, square, player, true);
            self.point_plies += 1;
            return Ok(player);
        }
        self.history.push(self.sums);
        let digits = player_digits(player);
        let features = features();
        let links = &features.links[square.row() * SIZE + square.col()];
        #[cfg(target_arch = "x86_64")]
        if self.model.use_avx
            && let Embedding::Global(rows) = &self.model.embedding
        {
            // The AVX kernel updates the same codes and accumulator in link order.
            unsafe { avx::update_global(rows, &mut self.codes, &mut self.sums, links, digits) };
            return Ok(player);
        }
        for &link in links {
            let codes = &mut self.codes[link.window];
            let region = features.windows[link.window].region;
            for ((code, sum), digit) in codes.iter_mut().zip(&mut self.sums).zip(digits) {
                let old = *code;
                *code += digit * link.place;
                self.model.embedding.change(sum, old, *code, region);
            }
        }
        Ok(player)
    }

    /// Undo moves made through this position, down to its initial board.
    pub fn undo(&mut self) -> Option<Square> {
        let square = self.undo_base()?;
        if let Some(threats) = &mut self.threats {
            threats.change(square, self.board.to_move(), false);
        }
        Some(square)
    }

    pub(crate) fn undo_with_threats(&mut self, threats: &mut ThreatTable) -> Option<Square> {
        let square = self.undo_base()?;
        threats.change(square, self.board.to_move(), false);
        Some(square)
    }

    fn undo_base(&mut self) -> Option<Square> {
        if let (Some(points), Embedding::Point(weights)) = (&mut self.points, &self.model.embedding)
        {
            self.point_plies = self.point_plies.checked_sub(1)?;
            let square = self
                .board
                .undo()
                .expect("point accumulator has a move to undo");
            points.change(&self.board, weights, square, self.board.to_move(), false);
            return Some(square);
        }
        let sums = self.history.pop()?;
        let square = self
            .board
            .undo()
            .expect("accumulator and board histories agree");
        let digits = player_digits(self.board.to_move());
        for &link in &features().links[square.row() * SIZE + square.col()] {
            for (code, digit) in self.codes[link.window].iter_mut().zip(digits) {
                *code -= digit * link.place;
            }
        }
        self.sums = sums;
        Some(square)
    }
}
