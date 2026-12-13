//! Value14 Swift 与轻量 Policy。两步预测只修正估值，不改变返回的排序分。
use std::io;

use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate};

use super::pt::Weights;
use crate::board::{CELL_COUNT as N, DIRECTIONS, SIZE};

type Matrix = Array2<f32>;
type Vector = Array1<f32>;
type Window = ([usize; 5], [f32; 2]);
const MASK: f32 = -1e9;

// 以下矩阵均由当前层按行连续生成。定长切片让编译器能向量化逐通道操作。
fn rows<const C: usize>(x: &Matrix) -> &[[f32; C]] {
    debug_assert_eq!(x.ncols(), C);
    x.as_slice().unwrap().as_chunks::<C>().0
}

fn rows_mut<const C: usize>(x: &mut Matrix) -> &mut [[f32; C]] {
    debug_assert_eq!(x.ncols(), C);
    x.as_slice_mut().unwrap().as_chunks_mut::<C>().0
}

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

fn attention_pool(board: &[u8; N], b: &Matrix, mut scores: Matrix) -> (Vector, Vector) {
    let points = rows::<32>(b);
    let logits = rows_mut::<32>(&mut scores);
    let empty = (0..N).filter(|&i| board[i] == 0);
    let mut max = [f32::NEG_INFINITY; 32];
    // 训练时先将占用点的特征置零，再取整盘各通道最大值。
    let mut peak = [if board.iter().any(|&c| c != 0) {
        0.0
    } else {
        f32::NEG_INFINITY
    }; 32];
    for i in empty.clone() {
        for k in 0..32 {
            max[k] = max[k].max(logits[i][k]);
            peak[k] = peak[k].max(points[i][k]);
        }
    }
    let mut totals = [0.0; 32];
    for i in empty.clone() {
        for k in 0..32 {
            logits[i][k] = (logits[i][k] - max[k]).exp();
            totals[k] += logits[i][k];
        }
    }
    let mut weighted = [0.0; 32];
    for i in empty {
        for k in 0..32 {
            weighted[k] += (logits[i][k] / totals[k]) * points[i][k];
        }
    }
    (Vector::from(weighted.to_vec()), Vector::from(peak.to_vec()))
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
    weight: [f32; 16],
    bias: [f32; 16],
}

impl Norm {
    fn load(w: &mut Weights<'_>, name: &str) -> io::Result<Self> {
        Ok(Self {
            weight: w
                .tensor(&format!("{name}.weight"), &[16])?
                .try_into()
                .unwrap(),
            bias: w
                .tensor(&format!("{name}.bias"), &[16])?
                .try_into()
                .unwrap(),
        })
    }

    fn moments(values: impl Iterator<Item = f32> + Clone, n: usize) -> (f32, f32) {
        let n = n as f64;
        let mean = values.clone().map(f64::from).sum::<f64>() / n;
        let var = values.map(|x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n;
        (mean as f32, (var + 1e-5).sqrt().recip() as f32)
    }

    fn layer(&self, x: &mut Matrix) {
        for row in rows_mut::<16>(x) {
            let (mean, inv) = Self::moments(row.iter().copied(), 16);
            for (c, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * inv * self.weight[c] + self.bias[c];
            }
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
        let input = rows::<16>(x);
        let cells = rows_mut::<48>(&mut features);
        for group in 0..8 {
            let start = 2 * group;
            let pair = input.iter().flat_map(|row| [row[start], row[start + 1]]);
            let (mean, inv) = Norm::moments(pair, 2 * N);
            for c in start..start + 2 {
                let scale = inv * self.norm.weight[c];
                for (cell, x) in cells.iter_mut().zip(input) {
                    cell[c] = silu((x[c] - mean) * scale + self.norm.bias[c]);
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
                        let neighbor = *cells[y * SIZE + x].first_chunk::<16>().unwrap();
                        for c in 0..16 {
                            cells[i][start + c] += neighbor[c];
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

    fn apply(
        &self,
        h: &Matrix,
        windows: &[Window],
        pooled: &mut Matrix,
        joined: &mut Matrix,
    ) -> Matrix {
        // 仅无混色窗口能回传消息，稀疏遍历等价于关联矩阵及其转置相乘。
        let points = rows::<32>(h);
        for (row, &(cells, counts)) in rows_mut::<34>(pooled).iter_mut().zip(windows) {
            let [a, b, c, d, e] = cells.map(|i| &points[i]);
            for k in 0..32 {
                row[k] = (a[k] + b[k] + c[k] + d[k] + e[k]) / 5.0;
            }
            row[32..].copy_from_slice(&counts);
        }
        let msg = self.project.apply(&self.message.hidden(pooled));
        let updates = rows_mut::<64>(joined);
        for (row, point) in updates.iter_mut().zip(points) {
            row[..32].copy_from_slice(point);
            row[32..].fill(0.0);
        }
        for ((cells, _), message) in windows.iter().zip(rows::<32>(&msg)) {
            for &cell in cells {
                let row = &mut updates[cell];
                for k in 0..32 {
                    row[32 + k] += message[k];
                }
            }
        }
        for row in updates {
            for value in &mut row[32..] {
                *value /= 5.0;
            }
        }
        h + self.update.hidden(joined)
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
        let mut input = Matrix::zeros((N, 35));
        for (i, row) in rows_mut::<35>(&mut input).iter_mut().enumerate() {
            row[..32].copy_from_slice(&active[i]);
            row[32 + board[i] as usize] = 1.0;
        }
        let empty = input.column(32);
        let mut spatial = self.stem.apply(&input);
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
        let mut features = Matrix::zeros((N, 51));
        let spatial = rows::<16>(&spatial);
        for (i, row) in rows_mut::<51>(&mut features).iter_mut().enumerate() {
            row[..32].copy_from_slice(&active[i]);
            row[32..48].copy_from_slice(&spatial[i]);
            row[48 + board[i] as usize] = 1.0;
        }
        let h = self.embed[1].hidden(&self.embed[0].hidden(&features));
        let windows = windows(board);
        let mut pooled = Matrix::zeros((windows.len(), 34));
        let mut joined = Matrix::zeros((N, 64));
        let a = self.attack.apply(&h, &windows, &mut pooled, &mut joined);
        let mut first = a.dot(&self.first);
        for i in 0..N {
            first[i] = if board[i] == 0 {
                first[i] + policy[i]
            } else {
                MASK
            };
        }
        let p = softmax(first) * empty;
        let intent = self.intent.apply(&a) * p.view().insert_axis(Axis(1));
        let b = self
            .answer
            .apply(&(&a + intent), &windows, &mut pooled, &mut joined);
        let mut second = b.dot(&self.second);
        for i in 0..N {
            second[i] = if board[i] == 0 {
                second[i] + (1.0 - p[i]).max(1e-6).ln()
            } else {
                MASK
            };
        }
        let q = softmax(second) * empty;
        let (weighted, peak) = attention_pool(board, &b, self.attention.apply(&b));
        let active = ArrayView2::from_shape((N, 32), active.as_flattened()).unwrap();
        let pooled = empty.dot(&active.mapv(|x| x * x)).mapv(f32::ln_1p);
        let count = N - empty.sum() as usize;
        let context = concatenate![
            Axis(0),
            pooled,
            softmax(Vector::from(raw.to_vec())),
            Vector::from(vec![count as f32 / N as f32, (count % 2) as f32]),
            p.dot(&a),
            q.dot(&b),
            weighted,
            peak
        ];
        let [input, hidden, output] = &self.output;
        let change = output.apply(&hidden.hidden(&input.hidden(&context.insert_axis(Axis(0)))));
        std::array::from_fn(|i| raw[i] + change[[0, i]])
    }
}
