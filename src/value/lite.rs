//! 四线特征同时供 Value14 和 Lite 排序使用。落子与撤销只更新经过该点的轴。
use std::io;
use std::sync::OnceLock;

use super::{Wdl, dense, forecast::Forecast, pt::Weights};
use crate::board::{Board, CELL_COUNT as N, DIRECTIONS, Player, SIZE, Square};

const OFFSETS: [isize; 8] = [-4, -3, -2, -1, 1, 2, 3, 4];
const ROWS: usize = 7381;

struct Geometry {
    empty: [[u16; 4]; N],
    links: [Vec<(usize, usize, u16)>; N],
}

fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let mut empty = [[0; 4]; N];
        let mut links = std::array::from_fn(|_| Vec::new());
        for (cell, codes) in empty.iter_mut().enumerate() {
            for (axis, (dr, dc)) in DIRECTIONS.into_iter().enumerate() {
                for (i, k) in OFFSETS.into_iter().enumerate() {
                    let r = (cell / SIZE).wrapping_add_signed(dr * k);
                    let c = (cell % SIZE).wrapping_add_signed(dc * k);
                    let place = 1 << (2 * i);
                    if r < SIZE && c < SIZE {
                        links[r * SIZE + c].push((cell, axis, place));
                    } else {
                        codes[axis] |= 3 * place;
                    }
                }
            }
        }
        Geometry { empty, links }
    })
}

pub(super) struct Codes([[u16; 4]; N]);

impl Codes {
    pub(super) fn new(board: &Board) -> Self {
        let mut codes = Self(geometry().empty);
        for (cell, stone) in board.cells().into_iter().enumerate() {
            if stone != 0 {
                codes.change(cell, u16::from(stone));
            }
        }
        codes
    }

    pub(super) fn toggle(&mut self, square: Square, player: Player) {
        self.change(square.row() * SIZE + square.col(), player as u16 + 1);
    }

    fn change(&mut self, cell: usize, digit: u16) {
        for &(center, axis, place) in &geometry().links[cell] {
            self.0[center][axis] ^= digit * place;
        }
    }
}

fn swapped(code: u16) -> u16 {
    ((code & 0x5555) << 1) | ((code & 0xaaaa) >> 1)
}

// 按与 Python 相同的顺序给合法的、镜像去重后的八格线编号。
fn dictionary() -> Vec<u16> {
    let mut ids = vec![0; 1 << 16];
    let mut count = 0;
    for code in 0..=u16::MAX {
        let edge = |i: usize| (code >> (2 * i)) & 3 == 3;
        if (1..4).any(|i| edge(i) && !edge(i - 1) || edge(7 - i) && !edge(8 - i)) {
            continue;
        }
        let mirror = swapped(code.reverse_bits());
        ids[code as usize] = if code > mirror {
            ids[mirror as usize]
        } else {
            count += 1;
            count - 1
        };
    }
    assert_eq!(count as usize, ROWS);
    ids
}

pub(super) struct Lite {
    ids: Vec<u16>,
    lines: Vec<[f32; 32]>,
    order: Vec<f32>,
    weight: [i32; 32],
    hidden: [[f32; 32]; 32],
    bias: [f32; 32],
    output: [[f32; 32]; 3],
    output_bias: [f32; 3],
    forecast: Forecast,
}

impl Lite {
    pub(super) fn load(w: &mut Weights<'_>) -> io::Result<Self> {
        let ids = dictionary();
        let mut rows = w.rows::<16>("lines", ROWS)?;
        let order = w.tensor("order", &[ROWS])?;
        let weight = w.tensor("weight", &[32])?;
        // 检查点保存浮点主权重。加载时只量化一次，和训练前向使用同一舍入规则。
        for x in rows.iter_mut().flatten() {
            *x = (*x * 1024.0).clamp(-4095.0, 4095.0).round_ties_even() / 1024.0;
        }
        if order.iter().any(|v| v.abs() > 32768.0) || weight.iter().any(|v| v.abs() > 3072.0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Value14 码表超出量化范围",
            ));
        }
        let mut lines = vec![[0.0; 32]; ROWS];
        for (code, &id) in ids.iter().enumerate() {
            let index = id as usize;
            if index == 0 && code != 0 {
                continue;
            }
            let other = ids[swapped(code as u16) as usize] as usize;
            lines[index][..16].copy_from_slice(&rows[index]);
            lines[index][16..].copy_from_slice(&rows[other]);
        }
        Ok(Self {
            ids,
            lines,
            order,
            weight: std::array::from_fn(|i| weight[i] as i32),
            hidden: w.rows("head.0.weight", 32)?.try_into().unwrap(),
            bias: w.tensor("head.0.bias", &[32])?.try_into().unwrap(),
            output: w.rows("head.2.weight", 3)?.try_into().unwrap(),
            output_bias: w.tensor("head.2.bias", &[3])?.try_into().unwrap(),
            forecast: Forecast::load(w)?,
        })
    }

    fn point(&self, codes: [u16; 4], white: bool) -> ([f32; 32], [usize; 4]) {
        let ids =
            codes.map(|code| self.ids[if white { swapped(code) } else { code } as usize] as usize);
        let [a, b, c, d] = ids.map(|i| &self.lines[i]);
        (
            std::array::from_fn(|j| (a[j] + b[j] + c[j] + d[j]).max(0.0)),
            ids,
        )
    }

    fn raw(&self, pooled: &[f32; 32]) -> [f32; 3] {
        let hidden = dense(&self.hidden, &self.bias, pooled).map(|v| v.max(0.0));
        dense(&self.output, &self.output_bias, &hidden)
    }

    pub(super) fn base(&self, board: &Board, codes: &Codes) -> Wdl {
        let mut pooled = [0.0; 32];
        let white = board.to_move() == Player::White;
        for square in board.legal_moves() {
            let cell = square.row() * SIZE + square.col();
            let (x, _) = self.point(codes.0[cell], white);
            for i in 0..32 {
                pooled[i] += x[i] * x[i];
            }
        }
        Wdl::from_logits(self.raw(&pooled))
    }

    pub(super) fn evaluate(&self, board: &Board, codes: &Codes, policy: &mut [f32; N]) -> Wdl {
        let white = board.to_move() == Player::White;
        let mut cells = board.cells();
        let mut pooled = [0.0; 32];
        let active = std::array::from_fn(|cell| {
            let (x, ids) = self.point(codes.0[cell], white);
            if cells[cell] == 0 {
                let mut dot = 0;
                for j in 0..32 {
                    pooled[j] += x[j] * x[j];
                    dot += (x[j] * 1024.0) as i32 * self.weight[j];
                }
                let order: f32 = ids.iter().map(|&i| self.order[i]).sum();
                policy[cell] = (order + (dot / 4096) as f32) / 256.0;
            } else if white {
                cells[cell] = 3 - cells[cell];
            }
            x
        });
        Wdl::from_logits(
            self.forecast
                .predict(&cells, &active, self.raw(&pooled), policy),
        )
    }
}
