use std::collections::HashMap;
use std::io::{self, Cursor, Read};

use repugnant_pickle::{SequenceType, Value, evaluate, ops::PickleOp, parse_ops};
use zip::ZipArchive;

use super::{
    ACCUMULATOR, Embedding, GROUPED_EMBEDDING, HIDDEN, OUTPUTS, PATTERNS, THREAT_KINDS, ValueModel,
    WINDOW_SIZE, features, point,
};
use crate::board::{Board, Player};

const MOTIF_RESIDUAL: usize = 16;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn number(value: &Value<'_>) -> Option<usize> {
    match value {
        Value::Int(n) => (*n).try_into().ok(),
        _ => None,
    }
}

fn global(value: &Value<'_>, module: &str, name: &str) -> bool {
    matches!(value, Value::Raw(op) if *op.as_ref() == PickleOp::GLOBAL(module, name))
}

struct Tensor {
    key: String,
    offset: usize,
    size: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
    float: bool,
}

impl Tensor {
    fn parse(value: &Value<'_>) -> Option<Self> {
        let Value::Global(call, args) = value else {
            return None;
        };
        if !global(call, "torch._utils", "_rebuild_tensor_v2") {
            return None;
        }
        let [Value::Seq(SequenceType::Tuple, args)] = args.as_slice() else {
            return None;
        };
        let [
            Value::PersId(storage),
            offset,
            Value::Seq(SequenceType::Tuple, dims),
            Value::Seq(SequenceType::Tuple, strides),
            ..,
        ] = args.as_slice()
        else {
            return None;
        };
        let Value::Seq(SequenceType::Tuple, storage) = &**storage else {
            return None;
        };
        let [
            Value::String("storage"),
            kind,
            Value::String(key),
            _,
            size,
            ..,
        ] = storage.as_slice()
        else {
            return None;
        };
        if key.is_empty() || !key.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        Some(Self {
            key: (*key).to_owned(),
            offset: number(offset)?,
            size: number(size)?,
            shape: dims.iter().map(number).collect::<Option<_>>()?,
            strides: strides.iter().map(number).collect::<Option<_>>()?,
            float: global(kind, "torch", "FloatStorage"),
        })
    }
}

struct Checkpoint<'a> {
    zip: ZipArchive<Cursor<&'a [u8]>>,
    prefix: String,
    tensors: HashMap<String, Tensor>,
}

impl<'a> Checkpoint<'a> {
    fn new(bytes: &'a [u8]) -> io::Result<Self> {
        let mut zip = ZipArchive::new(Cursor::new(bytes))
            .map_err(|err| invalid(format!("invalid PyTorch archive: {err}")))?;
        let prefix = zip
            .file_names()
            .find_map(|name| {
                name.strip_suffix("data.pkl")
                    .filter(|p| p.is_empty() || p.ends_with('/'))
            })
            .ok_or_else(|| invalid("PyTorch state dictionary is missing data.pkl"))?
            .to_owned();
        match zip.by_name(&format!("{prefix}byteorder")) {
            Ok(mut file) => {
                let mut order = [0; 6];
                file.read_exact(&mut order)?;
                if &order != b"little" {
                    return Err(invalid("unsupported PyTorch byte order"));
                }
            }
            Err(zip::result::ZipError::FileNotFound) => {}
            Err(err) => return Err(invalid(format!("invalid PyTorch byte order entry: {err}"))),
        }
        let mut metadata = Vec::new();
        zip.by_name(&format!("{prefix}data.pkl"))
            .map_err(|err| invalid(format!("cannot open PyTorch metadata: {err}")))?
            .take(1 << 20)
            .read_to_end(&mut metadata)?;
        let (_, ops) = parse_ops::<nom::error::Error<&[u8]>>(&metadata)
            .map_err(|_| invalid("invalid PyTorch pickle metadata"))?;
        let (values, _) = evaluate(&ops, true)
            .map_err(|err| invalid(format!("invalid PyTorch state dictionary: {err}")))?;
        let dict = values
            .first()
            .ok_or_else(|| invalid("empty PyTorch state dictionary"))?;
        let dict = if let Value::Build(dict, _) = dict {
            dict.as_ref()
        } else {
            dict
        };
        let items = match dict {
            Value::Global(call, args) if global(call, "collections", "OrderedDict") => {
                match args.as_slice() {
                    [_, Value::Seq(SequenceType::Tuple, items), ..] => items,
                    _ => return Err(invalid("invalid PyTorch OrderedDict")),
                }
            }
            Value::Seq(SequenceType::Dict, items) => items,
            _ => return Err(invalid("expected a PyTorch Value state_dict")),
        };
        let tensors = items
            .iter()
            .filter_map(|item| {
                let Value::Seq(SequenceType::Tuple, pair) = item else {
                    return None;
                };
                let [Value::String(name), tensor] = pair.as_slice() else {
                    return None;
                };
                Some(((*name).to_owned(), Tensor::parse(tensor)?))
            })
            .collect();
        Ok(Self {
            zip,
            prefix,
            tensors,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn shape(&self, name: &str) -> io::Result<&[usize]> {
        self.tensors
            .get(name)
            .map(|tensor| tensor.shape.as_slice())
            .ok_or_else(|| invalid(format!("missing or unsupported PyTorch tensor {name}")))
    }

    fn tensor(&mut self, name: &str, shape: &[usize]) -> io::Result<Vec<f32>> {
        let malformed = || {
            invalid(format!(
                "expected a contiguous float32 tensor {name} with shape {shape:?}"
            ))
        };
        let tensor = self.tensors.get(name).ok_or_else(malformed)?;
        if !tensor.float || tensor.shape != shape || tensor.strides.len() != shape.len() {
            return Err(malformed());
        }
        let mut count = 1;
        for (&dim, &stride) in shape.iter().zip(&tensor.strides).rev() {
            if dim > 1 && stride != count {
                return Err(malformed());
            }
            count *= dim;
        }
        if tensor.offset > tensor.size || tensor.size - tensor.offset < count {
            return Err(malformed());
        }
        let mut file = self
            .zip
            .by_name(&format!("{}data/{}", self.prefix, tensor.key))
            .map_err(|err| invalid(format!("missing storage for {name}: {err}")))?;
        let start = tensor.offset.checked_mul(4).ok_or_else(malformed)? as u64;
        if start > file.size() || file.size() - start < (count * 4) as u64 {
            return Err(malformed());
        }
        io::copy(&mut file.by_ref().take(start), &mut io::sink())?;
        let mut raw = vec![0; count * 4];
        file.read_exact(&mut raw)?;
        let values: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(invalid(format!("non-finite PyTorch weights in {name}")));
        }
        Ok(values)
    }

    fn rows<const WIDTH: usize>(
        &mut self,
        name: &str,
        height: usize,
    ) -> io::Result<Vec<[f32; WIDTH]>> {
        Ok(self
            .tensor(name, &[height, WIDTH])?
            .as_chunks::<WIDTH>()
            .0
            .to_vec())
    }
}

fn canonical(mut code: usize, length: usize) -> usize {
    let original = code;
    let mut reversed = 0;
    for _ in 0..length {
        reversed = reversed << 2 | code & 3;
        code >>= 2;
    }
    original.min(reversed)
}

fn tactical(code: usize) -> bool {
    (0..2).any(|start| {
        (1..=2).any(|player| {
            let digits = (start..start + 5).map(|i| code >> (2 * i) & 3);
            digits.clone().all(|digit| digit == 0 || digit == player)
                && digits.filter(|&digit| digit == player).count() >= 3
        })
    })
}

fn motif_rows(weights: &mut Checkpoint<'_>) -> io::Result<Vec<[f32; ACCUMULATOR]>> {
    let four = weights.rows::<ACCUMULATOR>("motif4.weight", 1 << 8)?;
    let five = weights.rows::<ACCUMULATOR>("motif5.weight", 1 << 10)?;
    let mut ids = [0; PATTERNS];
    let mut next = 1;
    for (code, id) in ids.iter_mut().enumerate() {
        if code == canonical(code, WINDOW_SIZE) && tactical(code) {
            *id = next;
            next += 1;
        }
    }
    let residual = weights.rows::<MOTIF_RESIDUAL>("residual.weight", next)?;
    let project = weights.rows::<MOTIF_RESIDUAL>("project.weight", ACCUMULATOR)?;
    Ok((0..PATTERNS)
        .map(|code| {
            let code = canonical(code, WINDOW_SIZE);
            let fours = [0, 2, 4].map(|shift| &four[canonical((code >> shift) & 255, 4)]);
            let fives = [0, 2].map(|shift| &five[canonical((code >> shift) & 1023, 5)]);
            std::array::from_fn(|i| {
                let four = (fours[0][i] + fours[1][i] + fours[2][i]) / 3.0_f32.sqrt();
                let five = (fives[0][i] + fives[1][i]) / 2.0_f32.sqrt();
                let extra: f32 = project[i]
                    .iter()
                    .zip(residual[ids[code]])
                    .map(|(a, b)| a * b)
                    .sum();
                four + five + extra
            })
        })
        .collect())
}

fn scale_rows<const WIDTH: usize>(rows: &mut [[f32; WIDTH]], scale: f32) -> io::Result<()> {
    for value in rows.iter_mut().flatten() {
        *value *= scale;
        if !value.is_finite() {
            return Err(invalid("non-finite folded Value weight"));
        }
    }
    Ok(())
}

pub(super) fn load(bytes: &[u8]) -> io::Result<ValueModel> {
    let mut checkpoint = Checkpoint::new(bytes)?;
    let width = match checkpoint.shape("hidden.weight")? {
        [HIDDEN, ACCUMULATOR] => ACCUMULATOR,
        [HIDDEN, point::WIDTH] => point::WIDTH,
        _ => return Err(invalid("unsupported Value hidden layer shape")),
    };
    let grouped = width == ACCUMULATOR
        && !checkpoint.has("motif4.weight")
        && checkpoint.shape("embedding.weight")? == [PATTERNS, GROUPED_EMBEDDING];
    let centered = checkpoint.has("accumulator_scale");
    let scale = if centered {
        checkpoint.tensor("accumulator_scale", &[])?[0]
    } else {
        1.0
    };
    let mut accumulator_bias = [0.0; ACCUMULATOR];
    accumulator_bias[..width].copy_from_slice(&checkpoint.tensor("accumulator_bias", &[width])?);
    let embedding = if width == point::WIDTH {
        let rows = checkpoint.rows::<{ point::CHANNELS }>("embedding.weight", point::PATTERNS)?;
        let quantized: Vec<_> = rows
            .iter()
            .map(|row| {
                row.map(|x| {
                    // PointValueNetwork already quantizes inside PyTorch's forward pass.
                    (x * 4096.0).round_ties_even().clamp(-32768.0, 32767.0) as i16
                })
            })
            .collect();
        let embedding: Vec<_> = (0..point::PATTERNS)
            .map(|code| quantized[canonical(code, 8)])
            .collect();
        let empty = point::PointState::new(&Board::default(), &embedding)
            .accumulator(Player::Black, &[0.0; ACCUMULATOR]);
        for (bias, value) in accumulator_bias.iter_mut().zip(empty) {
            *bias -= value;
        }
        Embedding::Point(embedding)
    } else if grouped {
        let mut rows = checkpoint.rows::<GROUPED_EMBEDDING>("embedding.weight", PATTERNS)?;
        scale_rows(&mut rows, scale)?;
        Embedding::Regional(rows)
    } else {
        let mut rows = if checkpoint.has("motif4.weight") {
            motif_rows(&mut checkpoint)?
        } else {
            let rows = checkpoint.rows::<ACCUMULATOR>("embedding.weight", PATTERNS)?;
            if checkpoint.has("d4_invariant") {
                (0..PATTERNS)
                    .map(|code| rows[canonical(code, WINDOW_SIZE)])
                    .collect()
            } else {
                rows
            }
        };
        scale_rows(&mut rows, scale)?;
        Embedding::Global(rows)
    };
    if centered && width == ACCUMULATOR {
        let mut empty = [0.0_f64; ACCUMULATOR];
        for window in &features().windows {
            embedding.add(&mut empty, window.border_code, window.region);
        }
        for (bias, value) in accumulator_bias.iter_mut().zip(empty) {
            *bias = (f64::from(*bias) - value) as f32;
        }
    }
    let threat_weights = checkpoint
        .has("threat_weights")
        .then(|| {
            if !grouped {
                return Err(invalid("threat weights require a regional Value embedding"));
            }
            let weights = checkpoint.rows::<GROUPED_EMBEDDING>("threat_weights", THREAT_KINDS)?;
            Ok(weights.try_into().expect("validated threat dimensions"))
        })
        .transpose()?;
    let weights = checkpoint.tensor("hidden.weight", &[HIDDEN, width])?;
    let hidden_weight = std::array::from_fn(|col| {
        std::array::from_fn(|row| {
            if col < width {
                weights[row * width + col]
            } else {
                0.0
            }
        })
    });
    if !accumulator_bias.iter().all(|value| value.is_finite()) {
        return Err(invalid("non-finite folded Value accumulator"));
    }
    Ok(ValueModel {
        embedding,
        threat_weights,
        accumulator_bias,
        hidden_weight,
        hidden_bias: checkpoint
            .tensor("hidden.bias", &[HIDDEN])?
            .try_into()
            .unwrap(),
        output_weight: checkpoint
            .rows::<HIDDEN>("output.weight", OUTPUTS)?
            .try_into()
            .unwrap(),
        output_bias: checkpoint
            .tensor("output.bias", &[OUTPUTS])?
            .try_into()
            .unwrap(),
        #[cfg(target_arch = "x86_64")]
        use_avx: std::is_x86_feature_detected!("avx"),
    })
}
