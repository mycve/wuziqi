use crate::board::{Board, CELL_COUNT, DIRECTIONS, Player, SIZE, Square, squares};

use super::ThreatTable;
use super::threats::THREAT_FEATURE_COUNT;

const PATTERNS: usize = 1 << 16;
const HALF: usize = SIZE.div_ceil(2);
pub const POLICY_WEIGHTS: usize = PATTERNS + HALF * HALF;
const EMBEDDING: usize = 8;
const HEAD: usize = POLICY_WEIGHTS + PATTERNS * EMBEDDING;
pub const VECTOR_POLICY_WEIGHTS: usize = HEAD + 2 * EMBEDDING;
const OFFSETS: [isize; 8] = [-4, -3, -2, -1, 1, 2, 3, 4];
const NO_CELL: u8 = u8::MAX;
const LINKS: [[u8; 32]; CELL_COUNT] = links_and_borders().0;
const BORDERS: [[u16; 4]; CELL_COUNT] = links_and_borders().1;

const fn links_and_borders() -> ([[u8; 32]; CELL_COUNT], [[u16; 4]; CELL_COUNT]) {
    let mut links = [[NO_CELL; 32]; CELL_COUNT];
    let mut borders = [[0; 4]; CELL_COUNT];
    let mut cell = 0;
    while cell < CELL_COUNT {
        let mut direction = 0;
        while direction < 4 {
            let (dr, dc) = DIRECTIONS[direction];
            let mut offset = 0;
            while offset < 8 {
                let row = (cell / SIZE) as isize + dr * OFFSETS[offset];
                let col = (cell % SIZE) as isize + dc * OFFSETS[offset];
                if row >= 0 && row < SIZE as isize && col >= 0 && col < SIZE as isize {
                    links[cell][direction * 8 + offset] =
                        (row as usize * SIZE + col as usize) as u8;
                } else {
                    borders[cell][direction] |= 3 << (2 * offset);
                }
                offset += 1;
            }
            direction += 1;
        }
        cell += 1;
    }
    (links, borders)
}

fn color_swap(code: u16) -> u16 {
    ((code & 0x5555) << 1) | ((code & 0xaaaa) >> 1)
}

fn canonical(code: u16) -> u16 {
    code.min(color_swap(code.reverse_bits()))
}

fn location(cell: usize) -> usize {
    let row = cell / SIZE;
    let col = cell % SIZE;
    let a = row.min(SIZE - 1 - row);
    let b = col.min(SIZE - 1 - col);
    a.min(b) * HALF + a.max(b)
}

fn candidate_logit<const VECTOR: bool>(codes: [usize; 4], cell: usize, weights: &[f32]) -> f32 {
    let base =
        codes.iter().map(|&code| weights[code]).sum::<f32>() + weights[PATTERNS + location(cell)];
    if !VECTOR {
        return base;
    }
    let offsets = codes.map(|code| POLICY_WEIGHTS + code * EMBEDDING);
    let mut interaction = 0.0;
    for dim in 0..EMBEDDING {
        let hidden = (weights[offsets[0] + dim]
            + weights[offsets[1] + dim]
            + weights[offsets[2] + dim]
            + weights[offsets[3] + dim]
            + weights[HEAD + dim])
            .max(0.0);
        interaction += hidden * weights[HEAD + EMBEDDING + dim];
    }
    base + interaction
}

pub struct PolicyPatterns([[u16; 4]; CELL_COUNT]);

impl PolicyPatterns {
    pub fn new(cells: &[u8; CELL_COUNT]) -> Self {
        let mut patterns = Self(BORDERS);
        for (cell, &stone) in cells.iter().enumerate() {
            if stone != 0 {
                patterns.toggle(cell, u16::from(stone));
            }
        }
        patterns
    }

    fn toggle(&mut self, cell: usize, stone: u16) {
        for (link, &target) in LINKS[cell].iter().enumerate() {
            if target != NO_CELL {
                // At the target the stone lies in the opposite direction.
                self.0[target as usize][link / 8] ^= stone << (2 * (7 - link % 8));
            }
        }
    }

    /// Input cells use 1 for the mover and 2 for the opponent.
    pub fn relative_codes(&self) -> [[u16; 4]; CELL_COUNT] {
        self.0.map(|codes| codes.map(canonical))
    }
}

pub struct SparsePolicy {
    patterns: PolicyPatterns,
    threats: ThreatTable,
}

impl SparsePolicy {
    pub fn new(board: &Board) -> Self {
        Self {
            patterns: PolicyPatterns::new(&board.cells()),
            threats: ThreatTable::new(board),
        }
    }

    pub fn change(&mut self, square: Square, player: Player, placed: bool) {
        self.patterns
            .toggle(square.row() * SIZE + square.col(), player as u16 + 1);
        self.threats.change(square, player, placed);
    }

    pub fn required_block(&self, player: Player) -> Option<u8> {
        let opposing = self.threats.wins(player.opponent());
        (opposing.count_ones() == 1 && self.threats.wins(player).count_ones() == 0)
            .then(|| opposing.trailing_zeros() as u8)
    }

    pub fn threat_counts(&self, player: Player) -> [u8; THREAT_FEATURE_COUNT] {
        self.threats.feature_counts(player)
    }

    pub fn priors(
        &self,
        cells: &[u8; CELL_COUNT],
        player: Player,
        weights: &[f32],
    ) -> [f32; CELL_COUNT] {
        if weights.len() == VECTOR_POLICY_WEIGHTS {
            self.priors_impl::<true>(cells, player, weights)
        } else {
            self.priors_impl::<false>(cells, player, weights)
        }
    }

    fn priors_impl<const VECTOR: bool>(
        &self,
        cells: &[u8; CELL_COUNT],
        player: Player,
        weights: &[f32],
    ) -> [f32; CELL_COUNT] {
        let wins = self.threats.wins(player);
        let forced: Vec<_> = squares(wins)
            .map(|square| square.row() * SIZE + square.col())
            .collect();
        let block = self.required_block(player).map(usize::from);
        let mut row = [0.0; CELL_COUNT];
        let mut peak = f32::NEG_INFINITY;
        for (cell, &stone) in cells.iter().enumerate() {
            let logit = if stone != 0 {
                f32::NEG_INFINITY
            } else {
                let codes = self.patterns.0[cell].map(|code| {
                    let relative = if player == Player::Black {
                        code
                    } else {
                        color_swap(code)
                    };
                    usize::from(canonical(relative))
                });
                candidate_logit::<VECTOR>(codes, cell, weights)
            };
            peak = peak.max(logit);
            row[cell] = logit;
        }
        let mut total = 0.0;
        for score in &mut row {
            *score = (*score - peak).exp();
            total += *score;
        }
        let ordinary_mass = if forced.is_empty() && block.is_none() {
            1.0
        } else {
            0.001
        };
        for score in &mut row {
            *score *= ordinary_mass / total;
        }
        if let Some(cell) = block {
            row[cell] += 1.0 - ordinary_mass;
        } else if !forced.is_empty() {
            for &cell in &forced {
                row[cell] += (1.0 - ordinary_mass) / forced.len() as f32;
            }
        }
        row
    }
}
