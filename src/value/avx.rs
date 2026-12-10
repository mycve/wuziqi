use std::arch::x86_64::*;

use super::{ACCUMULATOR, Accumulators, HIDDEN, WindowLink};

const _: () = assert!(HIDDEN == 32 && ACCUMULATOR.is_multiple_of(8));

#[target_feature(enable = "avx")]
pub(super) fn hidden(input: &[f32], weights: &[[f32; HIDDEN]; ACCUMULATOR]) -> [f32; HIDDEN] {
    let zero = _mm256_set1_ps(-0.0);
    let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
    // There are four complete, unaligned eight-float lanes in every weight row.
    unsafe {
        for (&input, row) in input.iter().zip(weights) {
            let x = _mm256_set1_ps(input);
            let row = row.as_ptr();
            a = _mm256_add_ps(a, _mm256_mul_ps(x, _mm256_loadu_ps(row)));
            b = _mm256_add_ps(b, _mm256_mul_ps(x, _mm256_loadu_ps(row.add(8))));
            c = _mm256_add_ps(c, _mm256_mul_ps(x, _mm256_loadu_ps(row.add(16))));
            d = _mm256_add_ps(d, _mm256_mul_ps(x, _mm256_loadu_ps(row.add(24))));
        }
        let mut out = [0.0; HIDDEN];
        let ptr = out.as_mut_ptr();
        _mm256_storeu_ps(ptr, a);
        _mm256_storeu_ps(ptr.add(8), b);
        _mm256_storeu_ps(ptr.add(16), c);
        _mm256_storeu_ps(ptr.add(24), d);
        out
    }
}
#[target_feature(enable = "avx")]
pub(super) fn update_global(
    rows: &[[f32; ACCUMULATOR]],
    codes: &mut [[usize; 2]],
    sums: &mut Accumulators,
    links: &[WindowLink],
    digits: [usize; 2],
) {
    for link in links {
        let codes = &mut codes[link.window];
        for ((code, sum), digit) in codes.iter_mut().zip(&mut *sums).zip(digits) {
            let old = *code;
            *code += digit * link.place;
            let old_row = rows[old].as_ptr();
            let new_row = rows[*code].as_ptr();
            let sum = sum.as_mut_ptr();
            // Each position is the start of a complete eight-float lane.
            unsafe {
                for i in (0..ACCUMULATOR).step_by(8) {
                    let delta = _mm256_sub_ps(
                        _mm256_loadu_ps(new_row.add(i)),
                        _mm256_loadu_ps(old_row.add(i)),
                    );
                    let dst = sum.add(i);
                    _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), delta));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::Embedding;

    #[test]
    fn avx_matches_portable_operation_order() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }

        let weights = std::array::from_fn(|i| {
            std::array::from_fn(|j| ((i * 19 + j * 3) % 101) as f32 / 71.0 - 0.7)
        });
        let inputs: [f32; ACCUMULATOR] = std::array::from_fn(|i| (i * 7 % 57) as f32 / 63.0);
        for width in [crate::value::point::WIDTH, ACCUMULATOR] {
            let mut expected = [-0.0; HIDDEN];
            for (&value, row) in inputs[..width].iter().zip(&weights) {
                for (sum, weight) in expected.iter_mut().zip(row) {
                    *sum += weight * value;
                }
            }
            let actual = unsafe { hidden(&inputs[..width], &weights) };
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }

        let rows: Vec<_> = (0..96)
            .map(|i| std::array::from_fn(|j| ((i * 7 + j * 13) % 91) as f32 / 53.0))
            .collect();
        let mut avx_codes = [[1, 2], [6, 5], [0, 0]];
        let mut portable_codes = avx_codes;
        let mut avx_sums = [[0.2; ACCUMULATOR], [-0.6; ACCUMULATOR]];
        let mut portable_sums = avx_sums;
        let links = [
            WindowLink {
                window: 1,
                place: 4,
            },
            WindowLink {
                window: 0,
                place: 16,
            },
            WindowLink {
                window: 2,
                place: 1,
            },
        ];
        let digits = [2, 1];
        unsafe { update_global(&rows, &mut avx_codes, &mut avx_sums, &links, digits) };
        let embedding = Embedding::Global(rows);
        for link in links {
            for ((code, sum), digit) in portable_codes[link.window]
                .iter_mut()
                .zip(&mut portable_sums)
                .zip(digits)
            {
                let old = *code;
                *code += digit * link.place;
                embedding.change(sum, old, *code, 0);
            }
        }
        assert_eq!(avx_codes, portable_codes);
        assert_eq!(
            avx_sums.map(|row| row.map(f32::to_bits)),
            portable_sums.map(|row| row.map(f32::to_bits)),
        );
    }
}
