//! Value14 Swift 与轻量 Policy。两步预测只修正估值，不改变返回的排序分。
use std::io;

use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};

use super::pt::Weights;
use crate::board::{CELL_COUNT as N, DIRECTIONS, SIZE};

type Matrix = Array2<f32>;
type Vector = Array1<f32>;
type Window = ([usize; 5], [f32; 2]);
const MASK: f32 = -1e9;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax(mut x: Vector) -> Vector {
    let max = x.fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    x.mapv_inplace(|v| (v - max).exp());
    let total = x.sum();
    x /= total;
    x
}

struct Linear {
    weight: Matrix,
    bias: Vector,
}

impl Linear {
    fn load(w: &mut Weights<'_>, name: &str, input: usize, output: usize) -> io::Result<Self> {
        let weight = w.tensor(&format!("{name}.weight"), &[output, input])?;
        Ok(Self {
            weight: Matrix::from_shape_vec((output, input), weight).unwrap(),
            bias: Vector::from(w.tensor(&format!("{name}.bias"), &[output])?),
        })
    }

    fn apply(&self, input: &Matrix) -> Matrix {
        input.dot(&self.weight.t()) + &self.bias
    }

    fn hidden(&self, input: &Matrix) -> Matrix {
        let mut x = self.apply(input);
        x.mapv_inplace(silu);
        x
    }
}

struct Norm {
    weight: Vector,
    bias: Vector,
}

impl Norm {
    fn load(w: &mut Weights<'_>, name: &str) -> io::Result<Self> {
        Ok(Self {
            weight: Vector::from(w.tensor(&format!("{name}.weight"), &[16])?),
            bias: Vector::from(w.tensor(&format!("{name}.bias"), &[16])?),
        })
    }

    fn moments(values: ArrayView2<'_, f32>) -> (f32, f32) {
        let n = values.len() as f64;
        let mean = values.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = values
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n;
        (mean as f32, (var + 1e-5).sqrt().recip() as f32)
    }

    fn layer(&self, x: &mut Matrix) {
        for mut row in x.rows_mut() {
            let (mean, inv) = Self::moments(row.view().insert_axis(Axis(0)));
            row.mapv_inplace(|v| (v - mean) * inv);
            row *= &self.weight;
            row += &self.bias;
        }
    }
}

struct Conv {
    norm: Norm,
    kernel: Matrix,
    dilation: isize,
}

impl Conv {
    fn load(w: &mut Weights<'_>, block: usize, layer: usize) -> io::Result<Self> {
        let name = format!("tower.blocks.{block}");
        let norm = Norm::load(w, &format!("{name}.{}", layer * 3))?;
        let weights = w.tensor(&format!("{name}.{}.weight", layer * 3 + 2), &[16, 16, 3])?;
        // 对称卷积的九个位置共享三组权重，按中心、正邻、斜邻合并。
        let kernel =
            Matrix::from_shape_fn((48, 16), |(i, o)| weights[(o * 16 + i % 16) * 3 + i / 16]);
        Ok(Self {
            norm,
            kernel,
            dilation: layer as isize + 1,
        })
    }

    fn apply(&self, x: &Matrix) -> Matrix {
        let mut features = Matrix::zeros((N, 48));
        for group in 0..8 {
            let start = 2 * group;
            let (mean, inv) = Norm::moments(x.slice(s![.., start..start + 2]));
            for c in start..start + 2 {
                let scale = inv * self.norm.weight[c];
                for i in 0..N {
                    features[[i, c]] = silu((x[[i, c]] - mean) * scale + self.norm.bias[c]);
                }
            }
        }
        for i in 0..N {
            for (axis, (dy, dx)) in DIRECTIONS.into_iter().enumerate() {
                let start = if axis < 2 { 16 } else { 32 };
                for d in [-self.dilation, self.dilation] {
                    let y = (i / SIZE).wrapping_add_signed(d * dy);
                    let x = (i % SIZE).wrapping_add_signed(d * dx);
                    if y < SIZE && x < SIZE {
                        for c in 0..16 {
                            let neighbor = features[[y * SIZE + x, c]];
                            features[[i, start + c]] += neighbor;
                        }
                    }
                }
            }
        }
        features.dot(&self.kernel)
    }
}

fn windows(board: &[u8; N]) -> Vec<Window> {
    let mut windows = Vec::with_capacity(396);
    for (dy, dx) in DIRECTIONS {
        for i in 0..N {
            if (i / SIZE).wrapping_add_signed(4 * dy) >= SIZE
                || (i % SIZE).wrapping_add_signed(4 * dx) >= SIZE
            {
                continue;
            }
            let step = (dy * SIZE as isize + dx) as usize;
            let cells = std::array::from_fn(|j| i + j * step);
            let mut counts = [0.0; 2];
            for cell in cells {
                if board[cell] != 0 {
                    counts[board[cell] as usize - 1] += 0.25;
                }
            }
            if counts[0] == 0.0 || counts[1] == 0.0 {
                windows.push((cells, counts));
            }
        }
    }
    windows
}

struct WindowPass {
    message: Linear,
    project: Linear,
    update: Linear,
}

impl WindowPass {
    fn load(w: &mut Weights<'_>, name: &str) -> io::Result<Self> {
        let name = format!("correction.{name}");
        Ok(Self {
            message: Linear::load(w, &format!("{name}.message.0"), 34, 32)?,
            project: Linear::load(w, &format!("{name}.message.2"), 32, 32)?,
            update: Linear::load(w, &format!("{name}.update.0"), 64, 32)?,
        })
    }

    fn apply(&self, h: &Matrix, windows: &[Window]) -> Matrix {
        // 仅无混色窗口能回传消息，稀疏遍历等价于关联矩阵及其转置相乘。
        let mut pooled = Matrix::zeros((windows.len(), 34));
        for (j, (cells, counts)) in windows.iter().enumerate() {
            let mut row = pooled.slice_mut(s![j, ..32]);
            for &cell in cells {
                row += &h.row(cell);
            }
            row /= 5.0;
            pooled[[j, 32]] = counts[0];
            pooled[[j, 33]] = counts[1];
        }
        let msg = self.project.apply(&self.message.hidden(&pooled));
        let mut shared = Matrix::zeros((N, 32));
        for (j, (cells, _)) in windows.iter().enumerate() {
            for &cell in cells {
                let mut row = shared.row_mut(cell);
                row += &msg.row(j);
            }
        }
        shared /= 5.0;
        h + self.update.hidden(&concatenate![Axis(1), h.view(), shared])
    }
}

pub(super) struct Forecast {
    stem: Linear,
    blocks: [[Conv; 2]; 2],
    policy: Vector,
    norm: Norm,
    embed: [Linear; 2],
    attack: WindowPass,
    first: Vector,
    intent: Linear,
    answer: WindowPass,
    second: Vector,
    attention: Linear,
    output: [Linear; 3],
}

impl Forecast {
    pub(super) fn load(w: &mut Weights<'_>) -> io::Result<Self> {
        Ok(Self {
            stem: Linear::load(w, "tower.stem", 35, 16)?,
            blocks: [
                [Conv::load(w, 0, 0)?, Conv::load(w, 0, 1)?],
                [Conv::load(w, 1, 0)?, Conv::load(w, 1, 1)?],
            ],
            policy: Vector::from(w.tensor("tower.policy.weight", &[1, 16])?),
            norm: Norm::load(w, "correction.norm")?,
            embed: [
                Linear::load(w, "correction.embed.0", 51, 32)?,
                Linear::load(w, "correction.embed.2", 32, 32)?,
            ],
            attack: WindowPass::load(w, "attack")?,
            first: Vector::from(w.tensor("correction.first.weight", &[1, 32])?),
            intent: Linear::load(w, "correction.intent", 32, 32)?,
            answer: WindowPass::load(w, "answer")?,
            second: Vector::from(w.tensor("correction.second.weight", &[1, 32])?),
            attention: Linear::load(w, "correction.attention", 32, 32)?,
            output: [
                Linear::load(w, "correction.output.0", 165, 64)?,
                Linear::load(w, "correction.output.2", 64, 32)?,
                Linear::load(w, "correction.output.4", 32, 3)?,
            ],
        })
    }

    pub(super) fn predict(
        &self,
        board: &[u8; N],
        active: &[[f32; 32]; N],
        raw: [f32; 3],
        policy: &mut [f32; N],
    ) -> [f32; 3] {
        let active = ArrayView2::from_shape((N, 32), active.as_flattened()).unwrap();
        let occupancy =
            Matrix::from_shape_fn((N, 3), |(i, c)| (board[i] as usize == c) as u8 as f32);
        let empty = occupancy.column(0);
        let mut spatial = self.stem.apply(&concatenate![Axis(1), active, occupancy]);
        for [first, second] in &self.blocks {
            let residual = second.apply(&first.apply(&spatial));
            spatial += &residual;
        }
        let delta = spatial.dot(&self.policy);
        for i in 0..N {
            policy[i] = if board[i] == 0 {
                policy[i] + delta[i]
            } else {
                MASK
            };
        }

        self.norm.layer(&mut spatial);
        let features = concatenate![Axis(1), active, spatial, occupancy];
        let h = self.embed[1].hidden(&self.embed[0].hidden(&features));
        let windows = windows(board);
        let a = self.attack.apply(&h, &windows);
        let first = a.dot(&self.first);
        let p = softmax(Vector::from_shape_fn(N, |i| {
            if board[i] == 0 {
                first[i] + policy[i]
            } else {
                MASK
            }
        })) * empty;
        let intent = self.intent.apply(&a) * p.view().insert_axis(Axis(1));
        let b = self.answer.apply(&(&a + intent), &windows);
        let second = b.dot(&self.second);
        let q = softmax(Vector::from_shape_fn(N, |i| {
            if board[i] == 0 {
                second[i] + (1.0 - p[i]).max(1e-6).ln()
            } else {
                MASK
            }
        })) * empty;

        let mut attention = self.attention.apply(&b);
        for (i, &stone) in board.iter().enumerate() {
            if stone != 0 {
                attention.row_mut(i).fill(MASK);
            }
        }
        let max = |x: &Matrix| x.fold_axis(Axis(0), f32::NEG_INFINITY, |a, &v| a.max(v));
        let maxima = max(&attention);
        attention -= &maxima;
        attention.mapv_inplace(f32::exp);
        let totals = attention.sum_axis(Axis(0));
        attention /= &totals;
        let masked = &b * &empty.insert_axis(Axis(1));
        let pooled = empty.dot(&active.mapv(|x| x * x)).mapv(f32::ln_1p);
        let count = N - empty.sum() as usize;
        let context = concatenate![
            Axis(0),
            pooled,
            softmax(Vector::from(raw.to_vec())),
            Vector::from(vec![count as f32 / N as f32, (count % 2) as f32]),
            p.dot(&a),
            q.dot(&b),
            (attention * &masked).sum_axis(Axis(0)),
            max(&masked)
        ];
        let [input, hidden, output] = &self.output;
        let change = output.apply(&hidden.hidden(&input.hidden(&context.insert_axis(Axis(0)))));
        std::array::from_fn(|i| raw[i] + change[[0, i]])
    }
}
