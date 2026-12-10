use std::time::{Duration, Instant};

use ethnum::U256;

use crate::board::{Board, Outcome, Player, Square, squares};

use super::ThreatTable;

const MAX_ATTACK_CANDIDATES: usize = 20;
const MAX_ATTACK_MOVES: u8 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VctWin {
    pub first: Square,
    pub plies: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VctReview {
    pub candidate: Option<VctWin>,
    pub verified_plies: Option<u8>,
    pub search_nodes: u32,
    pub verification_nodes: u32,
}

/// Review an attacking win for the player to move. The search and independent
/// defensive verification each receive the requested time and node budget.
pub fn review_vct(board: &Board, nodes: u32, phase_time: Duration) -> VctReview {
    let mut board = board.clone();
    let mut threats = ThreatTable::new(&board);
    let mut search = ProofSearch::new(Instant::now() + phase_time, nodes);
    let candidate = search
        .attack(&mut board, &mut threats, MAX_ATTACK_MOVES)
        .map(|(first, plies)| VctWin {
            first,
            plies: plies as u8,
        });
    let mut verification = ProofSearch::new(Instant::now() + phase_time, nodes);
    let verified_plies = candidate.and_then(|win| {
        verification
            .verify(&mut board, &mut threats, win.first, MAX_ATTACK_MOVES)
            .map(|plies| plies as u8)
    });
    VctReview {
        candidate,
        verified_plies,
        search_nodes: search.nodes,
        verification_nodes: verification.nodes,
    }
}

struct ProofSearch {
    deadline: Instant,
    remaining: u32,
    nodes: u32,
    full_defenses: bool,
}

impl ProofSearch {
    fn new(deadline: Instant, nodes: u32) -> Self {
        Self {
            deadline,
            remaining: nodes,
            nodes: 0,
            full_defenses: false,
        }
    }

    fn verify(
        &mut self,
        board: &mut Board,
        threats: &mut ThreatTable,
        first: Square,
        attacks: u8,
    ) -> Option<i32> {
        self.full_defenses = true;
        if !self.step() || board.stone_at(first).is_some() {
            return None;
        }
        let player = board.to_move();
        play(board, threats, first);
        let result = self.defend(board, threats, player, attacks - 1);
        undo(board, threats, first);
        result.map(|distance| 1 + distance)
    }

    fn step(&mut self) -> bool {
        if self.remaining == 0 || Instant::now() >= self.deadline {
            return false;
        }
        self.remaining -= 1;
        self.nodes += 1;
        true
    }

    fn attack(
        &mut self,
        board: &mut Board,
        threats: &mut ThreatTable,
        attacks: u8,
    ) -> Option<(Square, i32)> {
        if attacks == 0 || board.outcome().is_some() || !self.step() {
            return None;
        }
        let player = board.to_move();
        if let Some(win) = squares(threats.wins(player)).next() {
            return Some((win, 1));
        }
        let opponent_wins = threats.wins(player.opponent());
        if opponent_wins.count_ones() >= 2 {
            return None;
        }
        let gains = if opponent_wins == U256::ZERO {
            threats.fours(player)
        } else {
            opponent_wins
        };
        if let Some(gain) =
            squares(gains).find(|&gain| threats.wins_created_by(gain, player).count_ones() >= 2)
        {
            return Some((gain, 3));
        }
        let moves = if opponent_wins != U256::ZERO {
            squares(opponent_wins).collect()
        } else {
            let mut moves = threats.moves(player, None);
            let fours = threats.fours(player);
            moves.sort_by_key(|square| fours & square.bit() == U256::ZERO);
            moves
        };
        for square in moves.into_iter().take(MAX_ATTACK_CANDIDATES) {
            if !self.step() {
                break;
            }
            play(board, threats, square);
            let proved = self.defend(board, threats, player, attacks - 1);
            undo(board, threats, square);
            if let Some(distance) = proved {
                return Some((square, 1 + distance));
            }
        }
        None
    }

    fn defend(
        &mut self,
        board: &mut Board,
        threats: &mut ThreatTable,
        attacker: Player,
        attacks: u8,
    ) -> Option<i32> {
        if !self.step() {
            return None;
        }
        if let Some(outcome) = board.outcome() {
            return (outcome == Outcome::Win(attacker)).then_some(0);
        }
        let defender = board.to_move();
        if threats.wins(defender) != U256::ZERO {
            return None;
        }
        let wins = threats.wins(attacker);
        if wins.count_ones() >= 2 {
            return Some(2);
        }
        let defenses = if wins != U256::ZERO {
            wins
        } else {
            // A future move with two winning endpoints certifies every reply
            // outside those three cells that cannot create a counter-four.
            let (gain, endpoints) = squares(threats.fours(attacker)).find_map(|square| {
                let wins = threats.wins_created_by(square, attacker);
                (wins.count_ones() >= 2).then_some((square, wins))
            })?;
            if self.full_defenses {
                board.empty()
            } else {
                gain.bit() | endpoints | threats.fours(defender)
            }
        };
        if attacks == 0 {
            return None;
        }
        let mut longest = if wins == U256::ZERO && !self.full_defenses {
            4
        } else {
            0
        };
        for square in squares(defenses) {
            if !self.step() {
                return None;
            }
            play(board, threats, square);
            let proved = self.attack(board, threats, attacks);
            undo(board, threats, square);
            longest = longest.max(1 + proved?.1);
        }
        Some(longest)
    }
}

fn play(board: &mut Board, threats: &mut ThreatTable, square: Square) {
    let player = board.to_move();
    board.play(square).unwrap();
    threats.change(square, player, true);
}

fn undo(board: &mut Board, threats: &mut ThreatTable, square: Square) {
    debug_assert!(board.stone_at(square).is_some());
    let removed = board.undo();
    debug_assert_eq!(removed, Some(square));
    threats.change(square, board.to_move(), false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn counterwin_refutes_an_apparent_double_threat() {
        let mut board = Board::default();
        board.play_path(&[82, 27, 84, 28, 96, 29, 70, 30]).unwrap();
        let mut threats = ThreatTable::new(&board);
        let mut proof = ProofSearch::new(Instant::now() + Duration::from_secs(1), 2048);
        assert!(proof.attack(&mut board, &mut threats, 3).is_none());
    }

    #[test]
    fn forks_and_rolls_back_the_board_and_threats() {
        let mut board = Board::default();
        board.play_path(&[82, 0, 84, 12, 96, 156, 70, 168]).unwrap();
        let start = board.cells();
        let mut threats = ThreatTable::new(&board);
        let mut proof = ProofSearch::new(Instant::now() + Duration::from_secs(1), 4096);
        let (move_, distance) = proof.attack(&mut board, &mut threats, 3).unwrap();
        assert_eq!(move_, Square::new(6, 5).unwrap());
        assert_eq!(distance, 5);
        let mut verify = ProofSearch::new(Instant::now() + Duration::from_secs(1), 50_000);
        assert_eq!(verify.verify(&mut board, &mut threats, move_, 3), Some(5));
        assert_eq!(board.cells(), start);
        let rebuilt = ThreatTable::new(&board);
        for player in [Player::Black, Player::White] {
            assert_eq!(threats.wins(player), rebuilt.wins(player));
            assert_eq!(threats.fours(player), rebuilt.fours(player));
        }
        let mut no_budget = ProofSearch::new(Instant::now() + Duration::from_secs(1), 0);
        assert!(no_budget.attack(&mut board, &mut threats, 3).is_none());
        assert_eq!(board.cells(), start);
    }
}
