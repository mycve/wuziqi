use std::fmt;

use ethnum::U256;

pub const SIZE: usize = 13;
pub const CELL_COUNT: usize = SIZE * SIZE;
const _: () = assert!(CELL_COUNT <= u8::MAX as usize);
const FULL_BOARD: U256 = U256::from_words((1 << (CELL_COUNT - 128)) - 1, u128::MAX);
pub(crate) const DIRECTIONS: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Player {
    Black,
    White,
}

impl Player {
    pub fn opponent(self) -> Self {
        match self {
            Self::Black => Self::White,
            Self::White => Self::Black,
        }
    }

    pub fn symbol(self) -> char {
        match self {
            Self::Black => 'X',
            Self::White => 'O',
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Square(u8);

impl Square {
    pub fn new(row: usize, col: usize) -> Option<Self> {
        (row < SIZE && col < SIZE).then(|| Self((row * SIZE + col) as u8))
    }

    pub fn row(self) -> usize {
        self.0 as usize / SIZE
    }

    pub fn col(self) -> usize {
        self.0 as usize % SIZE
    }

    pub(crate) fn bit(self) -> U256 {
        U256::ONE << self.0
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", (b'A' + self.col() as u8) as char, self.row() + 1)
    }
}

pub(crate) fn squares(mut bits: U256) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || {
        if bits == U256::ZERO {
            return None;
        }
        let square = Square(bits.trailing_zeros() as u8);
        bits &= bits - U256::ONE;
        Some(square)
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    Win(Player),
    Draw,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoveError {
    GameOver,
    Occupied,
}

#[derive(Clone, Debug)]
pub struct Board {
    stones: [U256; 2],
    to_move: Player,
    outcome: Option<Outcome>,
    history: Vec<Square>,
}

impl Default for Board {
    fn default() -> Self {
        Self {
            stones: [U256::ZERO; 2],
            to_move: Player::Black,
            outcome: None,
            history: Vec::with_capacity(CELL_COUNT),
        }
    }
}

impl Board {
    pub fn to_move(&self) -> Player {
        self.to_move
    }

    pub fn outcome(&self) -> Option<Outcome> {
        self.outcome
    }

    pub fn stone_at(&self, square: Square) -> Option<Player> {
        [Player::Black, Player::White]
            .into_iter()
            .find(|&player| self.stones(player) & square.bit() != U256::ZERO)
    }

    pub fn legal_moves(&self) -> impl Iterator<Item = Square> {
        squares(if self.outcome.is_none() {
            self.empty()
        } else {
            U256::ZERO
        })
    }

    pub fn play(&mut self, square: Square) -> Result<(), MoveError> {
        if self.outcome.is_some() {
            return Err(MoveError::GameOver);
        }
        if self.empty() & square.bit() == U256::ZERO {
            return Err(MoveError::Occupied);
        }
        let player = self.to_move;
        self.stones[player as usize] |= square.bit();
        self.history.push(square);
        self.to_move = player.opponent();
        if self.has_five(square, player) {
            self.outcome = Some(Outcome::Win(player));
        } else if self.history.len() == CELL_COUNT {
            self.outcome = Some(Outcome::Draw);
        }
        Ok(())
    }

    pub fn undo(&mut self) -> Option<Square> {
        let square = self.history.pop()?;
        self.to_move = self.to_move.opponent();
        self.stones[self.to_move as usize] &= !square.bit();
        self.outcome = None;
        Some(square)
    }

    pub(crate) fn empty(&self) -> U256 {
        FULL_BOARD ^ (self.stones[0] | self.stones[1])
    }

    pub(crate) fn stones(&self, player: Player) -> U256 {
        self.stones[player as usize]
    }

    pub(crate) fn key(&self) -> [U256; 2] {
        self.stones
    }

    /// Update the board to a row-major move sequence, retaining the shared prefix.
    /// An illegal move leaves the board at the last valid prefix.
    pub fn play_path(&mut self, path: &[u8]) -> Option<()> {
        self.play_path_with(path, |_, _, _| {})
    }

    /// Report each successful change with `true` for placement and `false` for removal.
    pub fn play_path_with(
        &mut self,
        path: &[u8],
        mut changed: impl FnMut(Square, Player, bool),
    ) -> Option<()> {
        let common = self
            .history
            .iter()
            .zip(path)
            .take_while(|(square, index)| square.0 == **index)
            .count();
        for _ in common..self.history.len() {
            let square = self.undo().expect("the old path has a move to undo");
            changed(square, self.to_move, false);
        }
        for &index in &path[common..] {
            let index = index as usize;
            let square = Square::new(index / SIZE, index % SIZE)?;
            let player = self.to_move;
            self.play(square).ok()?;
            changed(square, player, true);
        }
        Some(())
    }

    /// Encode the board in row-major order using 0 for empty, 1 for black and 2 for white.
    pub fn cells(&self) -> [u8; CELL_COUNT] {
        let mut cells = [0; CELL_COUNT];
        for square in squares(self.stones(Player::Black)) {
            cells[square.0 as usize] = 1;
        }
        for square in squares(self.stones(Player::White)) {
            cells[square.0 as usize] = 2;
        }
        cells
    }

    fn has_five(&self, square: Square, player: Player) -> bool {
        DIRECTIONS.into_iter().any(|(row, col)| {
            1 + self.count_ray(square, row, col, player)
                + self.count_ray(square, -row, -col, player)
                >= 5
        })
    }

    fn count_ray(&self, square: Square, row_step: isize, col_step: isize, player: Player) -> usize {
        let mut row = square.row() as isize + row_step;
        let mut col = square.col() as isize + col_step;
        let mut count = 0;
        while let Some(next) = Square::new(row as usize, col as usize) {
            if self.stones(player) & next.bit() == U256::ZERO {
                break;
            }
            count += 1;
            row += row_step;
            col += col_step;
        }
        count
    }
}
