use std::mem::MaybeUninit;
use std::time::Duration;
use std::{slice, thread};

use wuziqi::board::{Board, CELL_COUNT, Outcome, Player};
use wuziqi::search::best_move_with_value;
use wuziqi::value::ValueModel;

use crate::RulePath;

#[repr(C)]
pub struct PairResult {
    candidate_black: i8,
    candidate_white: i8,
}

#[repr(C)]
pub struct SearchScore {
    score: i32,
    depth: u8,
}

/// Evaluate independent positions with a fixed-depth Alpha-Beta search.
///
/// # Safety
/// The input buffers must be readable for the declared lengths, output must
/// have `count` writable entries, and the buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_scores(
    weights: *const u8,
    weights_len: usize,
    paths: *const RulePath,
    output: *mut MaybeUninit<SearchScore>,
    count: u32,
    depth: u8,
    time_ms: u32,
    workers: u32,
) -> bool {
    if weights.is_null()
        || paths.is_null()
        || output.is_null()
        || count == 0
        || depth == 0
        || time_ms == 0
        || workers == 0
    {
        return false;
    }
    let Ok(model) = ValueModel::from_bytes(unsafe { slice::from_raw_parts(weights, weights_len) })
    else {
        return false;
    };
    let paths = unsafe { slice::from_raw_parts(paths, count as usize) };
    let output = unsafe { slice::from_raw_parts_mut(output, count as usize) };
    let chunk = paths.len().div_ceil(workers as usize);
    let limit = Duration::from_millis(time_ms.into());
    thread::scope(|scope| {
        for (paths, output) in paths.chunks(chunk).zip(output.chunks_mut(chunk)) {
            let model = &model;
            scope.spawn(move || {
                for (path, reply) in paths.iter().zip(output) {
                    let mut board = Board::default();
                    let result = path.moves.get(..path.len as usize).and_then(|moves| {
                        board.play_path(moves)?;
                        best_move_with_value(&board, model, depth, limit)
                    });
                    reply.write(match result {
                        Some(result) => SearchScore {
                            score: result.score.unwrap_or(i32::MIN),
                            depth: result.depth,
                        },
                        None => SearchScore {
                            score: i32::MIN,
                            depth: 0,
                        },
                    });
                }
            });
        }
    });
    true
}

fn play(
    candidate: &ValueModel,
    reference: &ValueModel,
    opening: &[u8; 2],
    color: Player,
    limit: Duration,
) -> i8 {
    let mut board = Board::default();
    board.play_path(opening).expect("validated opening");
    loop {
        if let Some(outcome) = board.outcome() {
            return match outcome {
                Outcome::Win(winner) if winner == color => 1,
                Outcome::Win(_) => -1,
                Outcome::Draw => 0,
            };
        }
        let model = if board.to_move() == color {
            candidate
        } else {
            reference
        };
        let result = best_move_with_value(&board, model, CELL_COUNT as u8, limit)
            .expect("a live position has a legal move");
        board
            .play(result.best_move)
            .expect("search returned a legal move");
    }
}

/// Evaluate two Value models with the same Alpha-Beta engine and wall time per move.
///
/// # Safety
/// Both weight buffers must be readable for their declared lengths. The opening
/// buffer must contain `pairs` two-byte openings, and output must have `pairs`
/// writable results. The buffers must stay valid and output must not overlap input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_arena(
    candidate: *const u8,
    candidate_len: usize,
    reference: *const u8,
    reference_len: usize,
    openings: *const [u8; 2],
    output: *mut MaybeUninit<PairResult>,
    pairs: u32,
    time_ms: u32,
    workers: u32,
) -> bool {
    if candidate.is_null()
        || reference.is_null()
        || openings.is_null()
        || output.is_null()
        || pairs == 0
        || workers == 0
        || time_ms == 0
    {
        return false;
    }
    let candidate = unsafe { slice::from_raw_parts(candidate, candidate_len) };
    let reference = unsafe { slice::from_raw_parts(reference, reference_len) };
    let (Ok(candidate), Ok(reference)) = (
        ValueModel::from_bytes(candidate),
        ValueModel::from_bytes(reference),
    ) else {
        return false;
    };
    let pairs = pairs as usize;
    let openings = unsafe { slice::from_raw_parts(openings, pairs) };
    if openings.iter().any(|&[black, white]| {
        black == white || black as usize >= CELL_COUNT || white as usize >= CELL_COUNT
    }) {
        return false;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, pairs) };
    let chunk = pairs.div_ceil((workers as usize).min(pairs));
    let limit = Duration::from_millis(u64::from(time_ms));
    thread::scope(|scope| {
        for (openings, output) in openings.chunks(chunk).zip(output.chunks_mut(chunk)) {
            let (candidate, reference) = (&candidate, &reference);
            scope.spawn(move || {
                for (opening, result) in openings.iter().zip(output) {
                    result.write(PairResult {
                        candidate_black: play(candidate, reference, opening, Player::Black, limit),
                        candidate_white: play(candidate, reference, opening, Player::White, limit),
                    });
                }
            });
        }
    });
    true
}
