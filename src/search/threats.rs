use ethnum::U256;

use crate::board::{Board, CELL_COUNT, DIRECTIONS, Player, SIZE, Square, squares};

const WIN_LENGTH: usize = 5;
const LINE_COUNT: usize = 2 * SIZE * (SIZE - WIN_LENGTH + 1) + 2 * (SIZE - WIN_LENGTH + 1).pow(2);
const LINKS_PER_SQUARE: usize = WIN_LENGTH * DIRECTIONS.len();
const NO_LINE: u16 = u16::MAX;
const WIN_POINT_PRIORITY: i32 = 512;
const CELL_BITS: u32 = 8;
const TIE_BITS: u32 = 12;
const PRIORITY_OFFSET: i32 = LINKS_PER_SQUARE as i32 * WIN_POINT_PRIORITY + 1;
const _: () = assert!((((SIZE - 1) << CELL_BITS) | (CELL_COUNT - 1)) < 1 << TIE_BITS);
const LINES: [U256; LINE_COUNT] = five_cell_lines();
static SQUARE_LINES: [[u16; LINKS_PER_SQUARE]; CELL_COUNT] = lines_by_square();
const SORT_TIES: [u32; CELL_COUNT] = sort_ties();
pub(super) type Priorities = [i32; CELL_COUNT];
const fn sort_ties() -> [u32; CELL_COUNT] {
    let mut keys = [0; CELL_COUNT];
    let mut cell = 0;
    while cell < CELL_COUNT {
        let distance = (cell / SIZE).abs_diff(SIZE / 2) + (cell % SIZE).abs_diff(SIZE / 2);
        keys[cell] = ((distance as u32) << CELL_BITS) | cell as u32;
        cell += 1;
    }
    keys
}

const fn five_cell_lines() -> [U256; LINE_COUNT] {
    let mut lines = [U256::ZERO; LINE_COUNT];
    let mut index = 0;
    let mut cell = 0;
    while cell < CELL_COUNT {
        let row = (cell / SIZE) as isize;
        let col = (cell % SIZE) as isize;
        let mut direction = 0;
        while direction < DIRECTIONS.len() {
            let (dr, dc) = DIRECTIONS[direction];
            let last_row = row + (WIN_LENGTH - 1) as isize * dr;
            let last_col = col + (WIN_LENGTH - 1) as isize * dc;
            if last_row >= 0
                && last_row < SIZE as isize
                && last_col >= 0
                && last_col < SIZE as isize
            {
                let mut words = [0_u128; 2];
                let mut step = 0;
                while step < WIN_LENGTH as isize {
                    let cell = ((row + step * dr) * SIZE as isize + col + step * dc) as usize;
                    words[cell / 128] |= 1 << (cell % 128);
                    step += 1;
                }
                lines[index] = U256::from_words(words[1], words[0]);
                index += 1;
            }
            direction += 1;
        }
        cell += 1;
    }
    lines
}

const fn lines_by_square() -> [[u16; LINKS_PER_SQUARE]; CELL_COUNT] {
    let mut by_square = [[NO_LINE; LINKS_PER_SQUARE]; CELL_COUNT];
    let mut counts = [0; CELL_COUNT];
    let mut index = 0;
    while index < LINES.len() {
        let (mut high, mut low) = LINES[index].into_words();
        while low != 0 {
            let cell = low.trailing_zeros() as usize;
            by_square[cell][counts[cell]] = index as u16;
            counts[cell] += 1;
            low &= low - 1;
        }
        while high != 0 {
            let cell = 128 + high.trailing_zeros() as usize;
            by_square[cell][counts[cell]] = index as u16;
            counts[cell] += 1;
            high &= high - 1;
        }
        index += 1;
    }
    by_square
}

fn index(square: Square) -> usize {
    square.row() * SIZE + square.col()
}

struct ThreatPoints {
    bits: U256,
    // Several lines can contribute the same point. Keep it until the last
    // contribution is removed.
    counts: [u8; CELL_COUNT],
}

impl Default for ThreatPoints {
    fn default() -> Self {
        Self {
            bits: U256::ZERO,
            counts: [0; CELL_COUNT],
        }
    }
}

impl ThreatPoints {
    fn change(&mut self, mut points: U256, added: bool) {
        while points != U256::ZERO {
            let cell = points.trailing_zeros() as usize;
            let bit = U256::ONE << cell as u32;
            let count = &mut self.counts[cell];
            if added {
                if *count == 0 {
                    self.bits |= bit;
                }
                *count += 1;
            } else {
                *count -= 1;
                if *count == 0 {
                    self.bits &= !bit;
                }
            }
            points ^= bit;
        }
    }
}

pub struct ThreatTable {
    empty: U256,
    // Low nibble holds the black count, high nibble the white count.
    lines: [u8; LINE_COUNT],
    wins: [ThreatPoints; 2],
    fours: [ThreatPoints; 2],
}

impl ThreatTable {
    pub fn new(board: &Board) -> Self {
        let mut table = Self {
            empty: board.empty(),
            lines: [0; LINE_COUNT],
            wins: Default::default(),
            fours: Default::default(),
        };
        let black = board.stones(Player::Black);
        let white = board.stones(Player::White);
        for (index, &line) in LINES.iter().enumerate() {
            let code = ((line & black).count_ones() | ((line & white).count_ones() << 4)) as u8;
            table.lines[index] = code;
            table.change_points(code, line, table.empty, true);
        }
        table
    }

    fn change_points(&mut self, code: u8, line: U256, empty: U256, added: bool) {
        let points = match code {
            0x03 => &mut self.fours[Player::Black as usize],
            0x04 => &mut self.wins[Player::Black as usize],
            0x30 => &mut self.fours[Player::White as usize],
            0x40 => &mut self.wins[Player::White as usize],
            _ => return,
        };
        points.change(line & empty, added);
    }

    pub fn change(&mut self, square: Square, player: Player, placed: bool) {
        let previous_empty = self.empty;
        self.empty ^= square.bit();
        let unit = 1 << (4 * player as usize);
        for &line in &SQUARE_LINES[index(square)] {
            if line == NO_LINE {
                break;
            }
            let index = usize::from(line);
            let old = self.lines[index];
            let new = if placed { old + unit } else { old - unit };
            self.lines[index] = new;
            self.change_points(old, LINES[index], previous_empty, false);
            self.change_points(new, LINES[index], self.empty, true);
        }
    }

    pub(super) fn wins(&self, player: Player) -> U256 {
        self.wins[player as usize].bits
    }

    pub(super) fn fours(&self, player: Player) -> U256 {
        self.fours[player as usize].bits
    }

    /// Whether a bounded VCT probe has an immediate win or four to investigate.
    pub fn has_forcing_attack(&self, player: Player) -> bool {
        self.wins(player) != U256::ZERO || self.fours(player) != U256::ZERO
    }

    /// Prove a continuous-four win using only forced blocks. An exhausted
    /// budget is inconclusive. Restore the incremental table on every path.
    pub fn continuous_four_win(
        &mut self,
        attacker: Player,
        fours_left: u8,
        step: &mut impl FnMut() -> bool,
    ) -> Option<(Square, u8)> {
        if let Some(win) = squares(self.wins(attacker)).next() {
            return Some((win, 1));
        }
        let defender = attacker.opponent();
        let defending_wins = self.wins(defender);
        if fours_left == 0 || defending_wins.count_ones() >= 2 {
            return None;
        }
        let mut candidates = self.fours(attacker);
        if defending_wins != U256::ZERO {
            candidates &= defending_wins;
        }
        let mut shortest = None;
        for gain in squares(candidates) {
            if !step() {
                break;
            }
            let wins = self.wins_created_by(gain, attacker);
            if wins.count_ones() >= 2 {
                return Some((gain, 3));
            }
            if fours_left == 1 || !step() {
                continue;
            }
            let block = squares(wins).next().expect("a four has a winning point");
            self.change(gain, attacker, true);
            self.change(block, defender, true);
            let tail = self.continuous_four_win(attacker, fours_left - 1, step);
            self.change(block, defender, false);
            self.change(gain, attacker, false);
            if let Some((_, plies)) = tail
                && shortest.is_none_or(|(_, best)| plies + 2 < best)
            {
                shortest = Some((gain, plies + 2));
            }
        }
        shortest
    }

    /// Search immediate wins or moves that can avoid a certified loss.
    /// Leave all legal moves available in a forced loss.
    pub fn tactical_candidates(&self, player: Player) -> Option<impl Iterator<Item = Square>> {
        let wins = self.wins(player);
        if wins != U256::ZERO {
            return Some(squares(wins));
        }
        let opponent = player.opponent();
        let their_wins = self.wins(opponent);
        match their_wins.count_ones() {
            0 => self
                .fork_defenses(opponent)
                .map(|blocks| blocks | self.fours(player))
                .filter(|&candidates| candidates != U256::ZERO)
                .map(squares),
            1 => Some(squares(their_wins)),
            _ => None,
        }
    }

    pub(super) fn wins_created_by(&self, square: Square, player: Player) -> U256 {
        let stones = 3 << (4 * player as usize);
        let empty_after = self.empty & !square.bit();
        let mut wins = U256::ZERO;
        for &line in &SQUARE_LINES[index(square)] {
            if line == NO_LINE {
                break;
            }
            let index = usize::from(line);
            if self.lines[index] == stones {
                wins |= LINES[index] & empty_after;
            }
        }
        wins
    }

    /// Squares that prevent every opposing move from creating two winning points.
    /// The caller handles immediate wins and its own counter-fours separately.
    pub(super) fn fork_defenses(&self, attacker: Player) -> Option<U256> {
        let mut defenses = self.empty;
        let mut has_fork = false;
        let fours = &self.fours[attacker as usize];
        for gain in squares(fours.bits) {
            if fours.counts[index(gain)] < 2 {
                continue;
            }
            let wins = self.wins_created_by(gain, attacker);
            let endpoints = wins.count_ones();
            if endpoints < 2 {
                continue;
            }
            has_fork = true;
            defenses &= gain.bit() | if endpoints == 2 { wins } else { U256::ZERO };
            if defenses == U256::ZERO {
                break;
            }
        }
        has_fork.then_some(defenses)
    }

    pub(super) fn priorities(&self) -> Priorities {
        let mut priorities = [0; CELL_COUNT];
        for (&code, &line) in self.lines.iter().zip(&LINES) {
            let weight = line_priority(code);
            if weight == 0 {
                continue;
            }
            for square in squares(line & self.empty) {
                priorities[index(square)] += weight;
            }
        }
        priorities
    }

    /// Derive priorities after `square` has been placed. Occupied entries are unused.
    pub(super) fn priorities_from_parent(
        &self,
        parent: &Priorities,
        square: Square,
        player: Player,
    ) -> Priorities {
        let mut priorities = *parent;
        let unit = 1 << (4 * player as usize);
        for &line in &SQUARE_LINES[index(square)] {
            if line == NO_LINE {
                break;
            }
            let index = usize::from(line);
            let current = self.lines[index];
            let delta = line_priority(current) - line_priority(current - unit);
            if delta == 0 {
                continue;
            }
            let (mut high, mut low) = (LINES[index] & self.empty).into_words();
            while low != 0 {
                priorities[low.trailing_zeros() as usize] += delta;
                low &= low - 1;
            }
            while high != 0 {
                priorities[128 + high.trailing_zeros() as usize] += delta;
                high &= high - 1;
            }
        }
        priorities
    }

    pub(super) fn moves(&self, player: Player, previous_move: Option<Square>) -> Vec<Square> {
        let opposing_wins = self.wins(player.opponent());
        if opposing_wins.count_ones() == 1 {
            return squares(opposing_wins).collect();
        }
        self.moves_from_priorities(previous_move, &self.priorities())
    }

    pub(super) fn moves_from_policy(
        &self,
        previous_move: Option<Square>,
        priority: &Priorities,
        logits: &[f32; CELL_COUNT],
    ) -> Vec<Square> {
        let mut moves: Vec<_> = squares(self.empty).collect();
        let score = |i: usize| logits[i] + priority[i] as f32 / 128.0;
        moves.sort_unstable_by(|&a, &b| {
            let (i, j) = (index(a), index(b));
            (Some(b) == previous_move)
                .cmp(&(Some(a) == previous_move))
                .then_with(|| score(j).total_cmp(&score(i)))
                .then_with(|| SORT_TIES[i].cmp(&SORT_TIES[j]))
        });
        moves
    }

    pub(super) fn moves_from_priorities(
        &self,
        previous_move: Option<Square>,
        priority: &Priorities,
    ) -> Vec<Square> {
        // Build each key once. Non-TT moves sort by descending priority, then center distance and cell.
        let mut keys = [0_u32; CELL_COUNT];
        let mut len = 0;
        for square in squares(self.empty) {
            let cell = index(square);
            keys[len] = if Some(square) == previous_move {
                cell as u32
            } else {
                (((PRIORITY_OFFSET - priority[cell]) as u32) << TIE_BITS) | SORT_TIES[cell]
            };
            len += 1;
        }
        keys[..len].sort_unstable();
        keys[..len]
            .iter()
            .map(|key| {
                let cell = (key & ((1 << CELL_BITS) - 1)) as usize;
                Square::new(cell / SIZE, cell % SIZE).expect("packed a valid square")
            })
            .collect()
    }
}

fn line_priority(code: u8) -> i32 {
    match code {
        0x01 | 0x10 => 2,
        0x02 | 0x20 => 12,
        0x03 | 0x30 => 72,
        0x04 | 0x40 => WIN_POINT_PRIORITY,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_order_matches_tuple_sort() {
        for branch in 0..12 {
            let mut board = Board::default();
            let mut table = ThreatTable::new(&board);
            let mut incremental = table.priorities();
            for step in 0..80 {
                let legal: Vec<_> = board.legal_moves().collect();
                if legal.is_empty() {
                    break;
                }
                let square = legal[(step * 31 + branch * 53) % legal.len()];
                let player = board.to_move();
                let opposing_wins = table.wins(player.opponent());
                let priorities = table.priorities();
                for &candidate in &legal {
                    assert_eq!(incremental[index(candidate)], priorities[index(candidate)]);
                }
                for previous in [None, Some(square)] {
                    let mut expected: Vec<_> = squares(table.empty).collect();
                    if opposing_wins.count_ones() == 1 {
                        expected.retain(|square| opposing_wins & square.bit() != U256::ZERO);
                    } else {
                        expected.sort_unstable_by_key(|candidate| {
                            let distance = candidate.row().abs_diff(SIZE / 2)
                                + candidate.col().abs_diff(SIZE / 2);
                            (
                                Some(*candidate) != previous,
                                -priorities[index(*candidate)],
                                distance,
                                index(*candidate),
                            )
                        });
                    }
                    assert_eq!(table.moves(player, previous), expected);
                }
                board.play(square).unwrap();
                table.change(square, player, true);
                incremental = table.priorities_from_parent(&incremental, square, player);
            }
        }
    }

    #[test]
    fn predicted_winning_replies_match_playing_each_four() {
        let mut board = Board::default();
        board
            .play_path(&[80, 0, 81, 2, 83, 4, 68, 6, 94, 8])
            .unwrap();
        let player = board.to_move();
        let mut table = ThreatTable::new(&board);
        assert_eq!(table.wins(player), U256::ZERO);
        let candidates = table.fours(player);
        assert_ne!(candidates, U256::ZERO);
        for candidate in squares(candidates) {
            let predicted = table.wins_created_by(candidate, player);
            table.change(candidate, player, true);
            assert_eq!(predicted, table.wins(player));
            table.change(candidate, player, false);
        }
    }

    #[test]
    fn fork_defenses_match_rechecking_every_legal_block() {
        let mut board = Board::default();
        board.play_path(&[83, 0, 84, 12, 85]).unwrap();
        let mut table = ThreatTable::new(&board);
        let expected = Square::new(6, 4).unwrap().bit() | Square::new(6, 8).unwrap().bit();
        assert_eq!(table.fork_defenses(Player::Black), Some(expected));
        for block in board.legal_moves() {
            table.change(block, Player::White, true);
            assert_eq!(
                expected & block.bit() != U256::ZERO,
                table.fork_defenses(Player::Black).is_none()
            );
            table.change(block, Player::White, false);
        }
        assert_eq!(table.fork_defenses(Player::Black), Some(expected));
    }

    fn check_against_full_scan(board: &Board, table: &ThreatTable) {
        let cells = board.cells();
        let mut wins = [[0; CELL_COUNT]; 2];
        let mut fours = [[0; CELL_COUNT]; 2];
        let mut priorities = [0; CELL_COUNT];

        for row in 0..SIZE as isize {
            for col in 0..SIZE as isize {
                for (dr, dc) in DIRECTIONS {
                    let last_row = row + 4 * dr;
                    let last_col = col + 4 * dc;
                    if !(0..SIZE as isize).contains(&last_row)
                        || !(0..SIZE as isize).contains(&last_col)
                    {
                        continue;
                    }
                    let mut color = 0;
                    let mut open = [0; WIN_LENGTH];
                    let mut count = 0;
                    let mut mixed = false;
                    for step in 0..WIN_LENGTH as isize {
                        let index = (row + step * dr) as usize * SIZE + (col + step * dc) as usize;
                        let stone = cells[index];
                        if stone == 0 {
                            open[count] = index;
                            count += 1;
                        } else if color == 0 || color == stone {
                            color = stone;
                        } else {
                            mixed = true;
                            break;
                        }
                    }
                    if mixed || color == 0 {
                        continue;
                    }
                    for &index in &open[..count] {
                        priorities[index] += [0, 2, 12, 72, 512, 0][WIN_LENGTH - count];
                        if count == 1 {
                            wins[usize::from(color - 1)][index] += 1;
                        } else if count == 2 {
                            fours[usize::from(color - 1)][index] += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(table.empty, board.empty());
        assert_eq!(table.priorities(), priorities);
        for player in [Player::Black, Player::White] {
            let offset = player as usize;
            assert_eq!(table.wins[offset].counts, wins[offset]);
            assert_eq!(table.fours[offset].counts, fours[offset]);
            for cell in 0..CELL_COUNT {
                let bit = U256::ONE << cell as u32;
                assert_eq!(
                    table.wins(player) & bit != U256::ZERO,
                    wins[offset][cell] > 0
                );
                assert_eq!(
                    table.fours(player) & bit != U256::ZERO,
                    fours[offset][cell] > 0
                );
            }
        }
    }

    fn play(board: &mut Board, table: &mut ThreatTable, square: Square) {
        let player = board.to_move();
        board.play(square).unwrap();
        table.change(square, player, true);
        check_against_full_scan(board, table);
    }

    fn undo(board: &mut Board, table: &mut ThreatTable) {
        let square = board.undo().unwrap();
        table.change(square, board.to_move(), false);
        check_against_full_scan(board, table);
    }

    #[test]
    fn incremental_table_agrees_after_every_play_undo_and_branch() {
        let mut random = 11_u32;
        for _ in 0..24 {
            let mut board = Board::default();
            let mut table = ThreatTable::new(&board);
            let mut played = 0;
            for _ in 0..125 {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if played > 0 && (board.outcome().is_some() || random.is_multiple_of(7)) {
                    undo(&mut board, &mut table);
                    played -= 1;
                } else {
                    let moves: Vec<_> = board.legal_moves().collect();
                    let square = moves[(random >> 8) as usize % moves.len()];
                    play(&mut board, &mut table, square);
                    played += 1;
                }
                // Search also starts directly from already populated roots.
                if random.is_multiple_of(13) {
                    check_against_full_scan(&board, &ThreatTable::new(&board));
                }
            }
            for _ in 0..played {
                undo(&mut board, &mut table);
            }
            assert_eq!(board.legal_moves().count(), CELL_COUNT);
        }
    }

    #[test]
    fn overlapping_wins_survive_removal_of_one_line_and_restore_on_undo() {
        let mut board = Board::default();
        let mut table = ThreatTable::new(&board);
        let center = Square::new(6, 6).unwrap();
        let black = [
            (6, 4),
            (6, 5),
            (6, 7),
            (6, 8),
            (4, 6),
            (5, 6),
            (7, 6),
            (8, 6),
        ];
        let white = [(0, 0), (0, 2), (0, 4), (0, 6), (0, 8), (0, 10), (0, 12)];
        for (ply, (row, col)) in black.into_iter().enumerate() {
            play(&mut board, &mut table, Square::new(row, col).unwrap());
            if let Some(&(row, col)) = white.get(ply) {
                play(&mut board, &mut table, Square::new(row, col).unwrap());
            }
        }
        assert_eq!(table.wins[0].counts[index(center)], 2);
        undo(&mut board, &mut table);
        assert_eq!(table.wins[0].counts[index(center)], 1);
        play(&mut board, &mut table, Square::new(8, 6).unwrap());
        play(&mut board, &mut table, center);
        assert_eq!(table.wins[0].counts[index(center)], 0);
        undo(&mut board, &mut table);
        assert_eq!(table.wins[0].counts[index(center)], 2);
        assert_eq!(board.outcome(), None);
    }
}
