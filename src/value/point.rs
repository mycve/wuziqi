use std::sync::OnceLock;

use ethnum::U256;

use crate::board::{Board, CELL_COUNT, DIRECTIONS, Player, SIZE, Square, squares};

pub(super) const CHANNELS: usize = 8;
pub(super) const WIDTH: usize = 10 * CHANNELS;
pub(super) const PATTERNS: usize = 1 << 16;
pub(super) const SCALE: f32 = 1.0 / (4096.0 * 16.0);
const OFFSETS: [isize; 8] = [-4, -3, -2, -1, 1, 2, 3, 4];

pub(super) type Weight = [i16; CHANNELS];
type Channels = [i32; CHANNELS];
type Code = [u16; 4];

#[derive(Clone, Copy)]
struct Link {
    anchor: Square,
    direction: usize,
    shift: usize,
}

struct Geometry {
    empty_codes: [Code; CELL_COUNT],
    links: [Vec<Link>; CELL_COUNT],
    regions: [usize; CELL_COUNT],
}

fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let mut geometry = Geometry {
            empty_codes: [[0; 4]; CELL_COUNT],
            links: std::array::from_fn(|_| Vec::new()),
            regions: [0; CELL_COUNT],
        };
        for cell in 0..CELL_COUNT {
            let (row, col) = (cell / SIZE, cell % SIZE);
            let anchor = Square::new(row, col).unwrap();
            let axis = |coordinate| usize::from(coordinate >= 4) + usize::from(coordinate >= 9);
            geometry.regions[cell] = 1 + 3 * axis(row) + axis(col);
            for (direction, (dr, dc)) in DIRECTIONS.into_iter().enumerate() {
                for (index, offset) in OFFSETS.into_iter().enumerate() {
                    let square = Square::new(
                        (row as isize + offset * dr) as usize,
                        (col as isize + offset * dc) as usize,
                    );
                    let shift = 2 * index;
                    if let Some(square) = square {
                        geometry.links[cell_index(square)].push(Link {
                            anchor,
                            direction,
                            shift,
                        });
                    } else {
                        geometry.empty_codes[cell][direction] |= 3 << shift;
                    }
                }
            }
        }
        geometry
    })
}

fn cell_index(square: Square) -> usize {
    square.row() * SIZE + square.col()
}

fn opposite(code: u16) -> usize {
    usize::from((code & 0x5555) << 1 | (code & 0xaaaa) >> 1)
}

pub(super) struct PointState {
    codes: [Code; CELL_COUNT],
    fused: [[Channels; 2]; CELL_COUNT],
    pool: [[[i32; CHANNELS]; 10]; 2],
}

impl PointState {
    pub(super) fn new(board: &Board, weights: &[Weight]) -> Self {
        let geometry = geometry();
        let empty = board.empty();
        let mut state = Self {
            codes: geometry.empty_codes,
            fused: [[[0; CHANNELS]; 2]; CELL_COUNT],
            pool: [[[0; CHANNELS]; 10]; 2],
        };
        for player in [Player::Black, Player::White] {
            let digit = player as u16 + 1;
            for square in squares(board.stones(player)) {
                for &link in &geometry.links[cell_index(square)] {
                    state.codes[cell_index(link.anchor)][link.direction] |= digit << link.shift;
                }
            }
        }
        for anchor in squares(empty) {
            let cell = cell_index(anchor);
            for code in state.codes[cell] {
                for (sum, row) in state.fused[cell]
                    .iter_mut()
                    .zip([&weights[usize::from(code)], &weights[opposite(code)]])
                {
                    for (slot, &weight) in sum.iter_mut().zip(row) {
                        *slot += i32::from(weight);
                    }
                }
            }
            state.toggle(cell, true);
        }
        state
    }

    fn toggle(&mut self, cell: usize, added: bool) {
        let region = geometry().regions[cell];
        for (pool, values) in self.pool.iter_mut().zip(self.fused[cell]) {
            for (channel, value) in values.into_iter().enumerate() {
                let value = if added { value.max(0) } else { -value.max(0) };
                pool[0][channel] += value;
                pool[region][channel] += value;
            }
        }
    }

    pub(super) fn change(
        &mut self,
        board: &Board,
        weights: &[Weight],
        square: Square,
        player: Player,
        placed: bool,
    ) {
        let geometry = geometry();
        let cell = cell_index(square);
        let empty = board.empty();
        let digit = player as u16 + 1;
        self.toggle(cell, !placed);
        for &link in &geometry.links[cell] {
            // An occupied anchor is restored only after every deeper move is undone.
            if empty & link.anchor.bit() == U256::ZERO {
                continue;
            }
            let anchor = cell_index(link.anchor);
            let code = &mut self.codes[anchor][link.direction];
            let old = *code;
            let delta = digit << link.shift;
            *code = if placed { old + delta } else { old - delta };
            let region = geometry.regions[anchor];
            let old_rows = [&weights[usize::from(old)], &weights[opposite(old)]];
            let new_rows = [&weights[usize::from(*code)], &weights[opposite(*code)]];
            for perspective in 0..2 {
                let sum = &mut self.fused[anchor][perspective];
                let pool = &mut self.pool[perspective];
                let old_row = old_rows[perspective];
                let new_row = new_rows[perspective];
                for channel in 0..CHANNELS {
                    let before = sum[channel];
                    let after = before + i32::from(new_row[channel]) - i32::from(old_row[channel]);
                    sum[channel] = after;
                    let delta = after.max(0) - before.max(0);
                    pool[0][channel] += delta;
                    pool[region][channel] += delta;
                }
            }
        }
    }

    pub(super) fn accumulator(&self, player: Player, bias: &[f32]) -> [f32; WIDTH] {
        std::array::from_fn(|index| {
            self.pool[player as usize][index / CHANNELS][index % CHANNELS] as f32 * SCALE
                + bias[index]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_pool_matches_full_rebuild_after_branching() {
        let weights: Vec<Weight> = (0..PATTERNS)
            .map(|code| {
                std::array::from_fn(|channel| ((code * (2 * channel + 3)) % 67) as i16 - 33)
            })
            .collect();
        let mut board = Board::default();
        board.play_path(&[84, 72, 97, 46]).unwrap();
        let mut state = PointState::new(&board, &weights);
        let root = state.pool;
        for branch in 0..5 {
            let mut depth = 0;
            for step in 0..35 {
                let legal: Vec<_> = board.legal_moves().collect();
                if legal.is_empty() {
                    break;
                }
                let square = legal[(step * 23 + branch * 7) % legal.len()];
                let player = board.to_move();
                board.play(square).unwrap();
                state.change(&board, &weights, square, player, true);
                assert_eq!(state.pool, PointState::new(&board, &weights).pool);
                depth += 1;
            }
            for _ in 0..depth {
                let square = board.undo().unwrap();
                state.change(&board, &weights, square, board.to_move(), false);
                assert_eq!(state.pool, PointState::new(&board, &weights).pool);
            }
            assert_eq!(state.pool, root);
        }
    }
}
