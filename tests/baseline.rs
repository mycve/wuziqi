use std::time::Duration;

use wuziqi::board::{Board, CELL_COUNT, MoveError, Outcome, Player, SIZE, Square};
use wuziqi::search::best_move_with_value;
use wuziqi::value::ValueModel;

mod common;

fn square(row: usize, col: usize) -> Square {
    Square::new(row, col).unwrap()
}

fn search(board: &Board, depth: u8, time: Duration) -> Option<wuziqi::search::SearchResult> {
    let model = ValueModel::from_bytes(&common::fixture()).unwrap();
    best_move_with_value(board, &model, depth, time)
}

fn position(moves: &[(usize, usize)]) -> Board {
    let mut board = Board::default();
    for &(row, col) in moves {
        board.play(square(row, col)).unwrap();
    }
    board
}

#[test]
fn six_in_a_row_wins_and_can_be_undone() {
    let mut board = position(&[
        (9, 7),
        (0, 0),
        (9, 8),
        (0, 2),
        (9, 10),
        (0, 4),
        (9, 11),
        (0, 6),
        (9, 12),
        (0, 8),
    ]);
    assert_eq!(board.play(square(9, 7)), Err(MoveError::Occupied));
    let winning_move = square(9, 9);
    assert_eq!(
        search(&board, 1, Duration::from_secs(1)).unwrap().best_move,
        winning_move
    );
    board.play(winning_move).unwrap();
    assert_eq!(board.outcome(), Some(Outcome::Win(Player::Black)));
    assert_eq!(board.legal_moves().count(), 0);
    assert_eq!(board.play(square(8, 8)), Err(MoveError::GameOver));
    assert_eq!(board.undo(), Some(winning_move));
    assert_eq!(board.to_move(), Player::Black);
    assert_eq!(board.outcome(), None);
    assert_eq!(board.stone_at(winning_move), None);
    assert_eq!(board.legal_moves().count(), CELL_COUNT - 10);
}

#[test]
fn white_wins_in_vertical_and_both_diagonal_directions() {
    for (dr, dc) in [(1, 0), (1, 1), (1, -1)] {
        let mut board = Board::default();
        for step in 0..5 {
            board.play(square(8, (step * 2) as usize)).unwrap();
            board
                .play(square((step * dr) as usize, (4 + step * dc) as usize))
                .unwrap();
        }
        assert_eq!(board.outcome(), Some(Outcome::Win(Player::White)));
    }
}

#[test]
fn last_move_distinguishes_a_win_from_a_draw() {
    let draw: [[bool; SIZE]; SIZE] =
        std::array::from_fn(|row| std::array::from_fn(|col| (row / 2 + col) % 2 == 0));
    let mut win = draw;
    win[0][..5].fill(true);
    win[1][..4].fill(false);
    for (rows, expected) in [(draw, Outcome::Draw), (win, Outcome::Win(Player::Black))] {
        let last = square(0, 0);
        let mut black = Vec::new();
        let mut white = Vec::new();
        for (row, pattern) in rows.into_iter().enumerate() {
            for (col, is_black) in pattern.into_iter().enumerate() {
                let cell = square(row, col);
                if cell != last {
                    if is_black {
                        black.push(cell);
                    } else {
                        white.push(cell);
                    }
                }
            }
        }
        let mut board = Board::default();
        for (black, white) in black.into_iter().zip(white) {
            board.play(black).unwrap();
            board.play(white).unwrap();
        }
        assert_eq!(board.legal_moves().collect::<Vec<_>>(), [last]);
        board.play(last).unwrap();
        assert_eq!(board.outcome(), Some(expected));
        assert_eq!(search(&board, 1, Duration::from_secs(1)), None);
    }
}

#[test]
fn search_takes_its_own_win_before_blocking() {
    let board = position(&[
        (1, 1),
        (1, 0),
        (1, 2),
        (0, 1),
        (1, 3),
        (0, 2),
        (1, 4),
        (0, 3),
        (8, 7),
        (0, 4),
    ]);
    let result = search(&board, 3, Duration::from_secs(5)).unwrap();
    assert_eq!(result.best_move, square(1, 5));
    assert_eq!(result.depth, 1);
}

#[test]
fn search_blocks_the_only_immediate_win() {
    let board = position(&[
        (8, 0),
        (0, 0),
        (8, 2),
        (0, 1),
        (8, 4),
        (0, 2),
        (8, 6),
        (0, 3),
    ]);
    let result = search(&board, 2, Duration::from_secs(1)).unwrap();
    assert_eq!(result.best_move, square(0, 4));
    assert_eq!(result.depth, 2);
    assert_eq!(board.to_move(), Player::Black);
    assert_eq!(board.stone_at(result.best_move), None);
    assert_eq!(board.legal_moves().count(), CELL_COUNT - 8);
}

#[test]
fn search_can_find_a_win_beyond_the_next_move() {
    let board = position(&[(4, 2), (0, 0), (4, 3), (0, 2), (4, 4), (0, 4)]);
    let result = search(&board, 3, Duration::from_secs(5)).unwrap();
    assert!([square(4, 1), square(4, 5)].contains(&result.best_move));
    assert_eq!(result.depth, 3);
    assert_eq!(board.outcome(), None);
    assert_eq!(board.legal_moves().count(), CELL_COUNT - 6);
}

#[test]
fn expired_search_returns_a_legal_fallback_and_preserves_the_board() {
    let board = Board::default();
    let result = search(&board, 3, Duration::ZERO).unwrap();
    assert_eq!(result.best_move, square(SIZE / 2, SIZE / 2));
    assert_eq!(result.depth, 0);
    assert_eq!(board.to_move(), Player::Black);
    assert_eq!(board.legal_moves().count(), CELL_COUNT);
}
