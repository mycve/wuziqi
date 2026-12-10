use std::fs;

use std::time::Duration;
use wuziqi::board::{Board, CELL_COUNT, MoveError, SIZE, Square};
use wuziqi::search::best_move_with_value;
use wuziqi::value::{ValueModel, Wdl};

const TOLERANCE: f32 = 1e-6;

mod common;
use common::fixture;

fn edge_preferring_model() -> ValueModel {
    let mut bytes = fixture();
    bytes[32..].fill(0);
    let mut set_weight = |index: usize, weight: f32| {
        let start = 32 + index * 4;
        bytes[start..start + 4].copy_from_slice(&weight.to_le_bytes());
    };
    // Opposing stone followed by five border cells in a window.
    set_weight(4094 * 128, 1.0);
    let hidden_start = 4096 * 128 + 128;
    set_weight(hidden_start, 1.0);
    let output_start = hidden_start + 32 * 128 + 32;
    set_weight(output_start + 2 * 32, 4.0);
    ValueModel::from_bytes(&bytes).unwrap()
}

fn assert_wdl(actual: Wdl, expected: Wdl) {
    let values = [actual.win, actual.draw, actual.loss];
    let expected_values = [expected.win, expected.draw, expected.loss];
    assert!(values.iter().all(|p| (0.0..=1.0).contains(p)));
    assert!((values.iter().sum::<f32>() - 1.0).abs() < TOLERANCE);
    for (value, expected) in values.into_iter().zip(expected_values) {
        assert!(
            (value - expected).abs() < TOLERANCE,
            "{actual:?} disagrees with {expected_values:?}"
        );
    }
}

#[test]
fn incremental_value_matches_rebuild_after_plays_undos_and_branching() {
    let model = ValueModel::from_bytes(&fixture()).unwrap();
    let mut board = Board::default();
    let corner = Square::new(SIZE - 1, SIZE - 1).unwrap();
    board.play(corner).unwrap();
    let mut position = model.position(board);
    let initial = position.evaluate();

    // Different branches from a nonempty root exercise both sides and edge windows.
    for branch in 0..12 {
        let mut history = Vec::new();
        for step in 0..60 {
            let legal: Vec<_> = position.board().legal_moves().collect();
            if legal.is_empty() {
                break;
            }
            let square = legal[(step * 23 + branch * 17) % legal.len()];
            history.push((square, position.evaluate()));
            position.play(square).unwrap();
            assert_wdl(position.evaluate(), model.evaluate(position.board()));
        }
        while let Some((square, prediction)) = history.pop() {
            assert_eq!(position.undo(), Some(square));
            assert_eq!(position.evaluate(), prediction);
            assert_wdl(position.evaluate(), model.evaluate(position.board()));
        }
        assert_eq!(position.undo(), None);
        assert_eq!(position.play(corner), Err(MoveError::Occupied));
        assert_eq!(position.evaluate(), initial);
    }
}

#[test]
fn rejects_incompatible_or_corrupt_weights() {
    let mut bytes = fixture();
    assert!(ValueModel::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    bytes[4] = 2;
    assert!(ValueModel::from_bytes(&bytes).is_err());
    bytes[4] = 1;
    bytes[32..36].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(ValueModel::from_bytes(&bytes).is_err());
}

#[test]
fn alpha_beta_uses_the_incremental_wdl_score_at_the_leaf() {
    let model = edge_preferring_model();
    let board = Board::default();
    let time = Duration::from_secs(5);
    let center = Square::new(SIZE / 2, SIZE / 2).unwrap();
    let edge = Square::new(SIZE / 2, 0).unwrap();
    let result = best_move_with_value(&board, &model, 1, time).unwrap();
    assert_eq!(result.depth, 1);
    assert_eq!(result.best_move, edge);
    assert_eq!(board.legal_moves().count(), CELL_COUNT);

    let root_score = |square| {
        let mut leaf = board.clone();
        leaf.play(square).unwrap();
        let wdl = model.evaluate(&leaf);
        wdl.loss - wdl.win
    };
    assert!(root_score(edge) > root_score(center));
}

#[test]
fn neural_search_still_finds_the_proven_win_and_the_only_defense() {
    let model = edge_preferring_model();
    let time = Duration::from_secs(5);
    let mut board = Board::default();
    for (row, col) in [(4, 2), (0, 0), (4, 3), (0, 2), (4, 4), (0, 4)] {
        board.play(Square::new(row, col).unwrap()).unwrap();
    }
    let result = best_move_with_value(&board, &model, 3, time).unwrap();
    assert_eq!(result.depth, 3);
    assert!([Square::new(4, 1).unwrap(), Square::new(4, 5).unwrap()].contains(&result.best_move));

    let mut board = Board::default();
    for (row, col) in [
        (8, 0),
        (0, 0),
        (8, 2),
        (0, 1),
        (8, 4),
        (0, 2),
        (8, 6),
        (0, 3),
    ] {
        board.play(Square::new(row, col).unwrap()).unwrap();
    }
    let only_defense = Square::new(0, 4).unwrap();
    assert_eq!(
        best_move_with_value(&board, &model, 2, time)
            .unwrap()
            .best_move,
        only_defense
    );
    let fallback = best_move_with_value(&board, &model, 2, Duration::ZERO).unwrap();
    assert_eq!((fallback.best_move, fallback.depth), (only_defense, 0));
    assert_eq!(board.legal_moves().count(), CELL_COUNT - 8);
}

#[test]
#[ignore = "requires weights and a reference generated by train/value.py"]
fn python_export_matches_rust() {
    let model = ValueModel::load(std::env::var_os("WUZIQI_VALUE_WEIGHTS").unwrap()).unwrap();
    let path = std::env::var_os("WUZIQI_VALUE_REFERENCE").unwrap();
    let reference = fs::read_to_string(path).unwrap();
    let mut position = model.position(Board::default());
    let mut expected = Vec::new();

    for (step, line) in reference.lines().enumerate() {
        let fields: Vec<_> = line.split_whitespace().collect();
        assert_eq!(fields.len(), 5);
        if step == 0 {
            assert_eq!(&fields[..2], ["-1", "-1"]);
        } else {
            let row = fields[0].parse().unwrap();
            let col = fields[1].parse().unwrap();
            position.play(Square::new(row, col).unwrap()).unwrap();
        }
        let wdl = Wdl {
            win: fields[2].parse().unwrap(),
            draw: fields[3].parse().unwrap(),
            loss: fields[4].parse().unwrap(),
        };
        assert_wdl(position.evaluate(), wdl);
        assert_wdl(model.evaluate(position.board()), wdl);
        expected.push(wdl);
    }

    assert!(expected.len() > 1);
    while expected.len() > 1 {
        expected.pop();
        assert!(position.undo().is_some());
        let wdl = *expected.last().unwrap();
        assert_wdl(position.evaluate(), wdl);
        assert_wdl(model.evaluate(position.board()), wdl);
    }
    assert_eq!(position.undo(), None);
}
