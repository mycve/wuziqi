use std::fs;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

use crate::board::{Board, CELL_COUNT, DIRECTIONS, MoveError, Player, SIZE, Square};
use crate::search::threats::ThreatTable;
#[cfg(target_arch = "x86_64")]
mod avx;
mod pt;

const WINDOW_SIZE: usize = 6;
// Each diagonal direction has SIZE² interior starts and 2*SIZE-1 boundary
// starts per step of padding. Rows and columns have SIZE boundary starts.
pub const VALUE_WINDOW_COUNT: usize = 4 * CELL_COUNT + 2 * (WINDOW_SIZE - 1) * (3 * SIZE - 1);
pub const DEFAULT_VALUE_PATH: &str = "value.pt";
const PATTERNS: usize = 4_usize.pow(WINDOW_SIZE as u32);
const ACCUMULATOR: usize = 128;
const HIDDEN: usize = 32;
const OUTPUTS: usize = 3;

type Accumulators = [[f32; ACCUMULATOR]; 2];

struct Window {
    cells: [Option<Square>; WINDOW_SIZE],
    border_code: usize,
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
                    features.windows.push(Window { cells, border_code });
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
    embedding: Vec<[f32; ACCUMULATOR]>,
    accumulator_bias: [f32; ACCUMULATOR],
    hidden_weight: [[f32; HIDDEN]; ACCUMULATOR],
    hidden_bias: [f32; HIDDEN],
    output_weight: [[f32; HIDDEN]; OUTPUTS],
    output_bias: [f32; OUTPUTS],
    #[cfg(target_arch = "x86_64")]
    use_avx: bool,
}

impl ValueModel {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        pt::load(bytes)
    }

    #[cfg(test)]
    pub(crate) fn neutral() -> Self {
        Self {
            embedding: vec![[0.0; ACCUMULATOR]; PATTERNS],
            accumulator_bias: [0.0; ACCUMULATOR],
            hidden_weight: [[0.0; HIDDEN]; ACCUMULATOR],
            hidden_bias: [0.0; HIDDEN],
            output_weight: [[0.0; HIDDEN]; OUTPUTS],
            output_bias: [0.0; OUTPUTS],
            #[cfg(target_arch = "x86_64")]
            use_avx: std::is_x86_feature_detected!("avx"),
        }
    }

    /// Compute WDL from scratch in the current player's perspective.
    pub fn evaluate(&self, board: &Board) -> Wdl {
        let (_, sums) = self.rebuild(board);
        self.predict(&sums[board.to_move() as usize])
    }

    pub fn position(&self, board: Board) -> ValuePosition<'_> {
        let (codes, sums) = self.rebuild(&board);
        ValuePosition {
            model: self,
            board,
            codes,
            sums,
            history: Vec::new(),
        }
    }

    fn rebuild(&self, board: &Board) -> (Vec<[usize; 2]>, Accumulators) {
        // Sum against the folded empty-board offset before rounding to f32.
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
                    for (slot, &weight) in sum.iter_mut().zip(&self.embedding[code]) {
                        *slot += f64::from(weight);
                    }
                }
                codes
            })
            .collect();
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

    fn predict(&self, sum: &[f32; ACCUMULATOR]) -> Wdl {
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
}

impl ValuePosition<'_> {
    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn evaluate(&self) -> Wdl {
        self.model
            .predict(&self.sums[self.board.to_move() as usize])
    }

    pub(crate) fn play_with_threats(
        &mut self,
        square: Square,
        threats: &mut ThreatTable,
    ) -> Result<(), MoveError> {
        let player = self.board.to_move();
        self.play(square)?;
        threats.change(square, player, true);
        Ok(())
    }

    pub fn play(&mut self, square: Square) -> Result<(), MoveError> {
        let player = self.board.to_move();
        self.board.play(square)?;
        self.history.push(self.sums);
        let digits = player_digits(player);
        let features = features();
        let links = &features.links[square.row() * SIZE + square.col()];
        let rows = &self.model.embedding;
        #[cfg(target_arch = "x86_64")]
        if self.model.use_avx {
            // The AVX kernel updates the same codes and accumulator in link order.
            unsafe { avx::update_global(rows, &mut self.codes, &mut self.sums, links, digits) };
            return Ok(());
        }
        for &link in links {
            let codes = &mut self.codes[link.window];
            for ((code, sum), digit) in codes.iter_mut().zip(&mut self.sums).zip(digits) {
                let old = *code;
                *code += digit * link.place;
                for ((slot, old), new) in sum.iter_mut().zip(&rows[old]).zip(&rows[*code]) {
                    *slot += new - old;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn undo_with_threats(&mut self, threats: &mut ThreatTable) -> Option<Square> {
        let square = self.undo()?;
        threats.change(square, self.board.to_move(), false);
        Some(square)
    }

    /// Undo moves made through this position, down to its initial board.
    pub fn undo(&mut self) -> Option<Square> {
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
