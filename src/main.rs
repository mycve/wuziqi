use std::ffi::OsString;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use wuziqi::board::{Board, CELL_COUNT, MoveError, Outcome, Player, SIZE, Square};
use wuziqi::search::SearchSession;
use wuziqi::value::{DEFAULT_VALUE_PATH, ValueModel};

const MOVE_TIME: Duration = Duration::from_millis(500);
const USAGE: &str = "用法：cargo run --release -- [black|white] [--value <value.pt|value.bin>]（默认执黑，使用 Rapfi 蒸馏权重）";

fn main() -> ExitCode {
    let (human, value_path) = match parse_args(std::env::args_os().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let model = match ValueModel::load(&value_path) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("无法加载 Value 权重 {}：{error}", value_path.display());
            return ExitCode::FAILURE;
        }
    };

    match play_game(human, &model, io::stdin().lock(), io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("读写失败：{error}");
            ExitCode::FAILURE
        }
    }
}

fn parse_args(
    mut args: impl Iterator<Item = OsString>,
) -> Result<Option<(Player, PathBuf)>, &'static str> {
    let mut human = None;
    let mut value = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("black") if human.is_none() => human = Some(Player::Black),
            Some("white") if human.is_none() => human = Some(Player::White),
            Some("--value") if value.is_none() => {
                value = Some(PathBuf::from(
                    args.next().ok_or("--value 需要权重文件路径。")?,
                ));
            }
            _ => return Err("命令行参数无效或重复。"),
        }
    }
    Ok(Some((
        human.unwrap_or(Player::Black),
        value.unwrap_or_else(|| PathBuf::from(DEFAULT_VALUE_PATH)),
    )))
}

fn play_game(
    human: Player,
    model: &ValueModel,
    mut input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    let mut board = Board::default();
    let mut search = SearchSession::new(model);
    let mut line = String::new();
    let color = if human == Player::Black {
        "黑（X）"
    } else {
        "白（O）"
    };
    writeln!(
        output,
        "{SIZE}×{SIZE} 五子棋。你执{color}。输入 A1–M13 落子，输入 q 退出。"
    )?;

    loop {
        print_board(&board, &mut output)?;
        if let Some(outcome) = board.outcome() {
            let message = match outcome {
                Outcome::Win(player) if player == human => "你赢了。",
                Outcome::Win(_) => "电脑赢了。",
                Outcome::Draw => "和棋。",
            };
            return writeln!(output, "{message}");
        }

        if board.to_move() == human {
            loop {
                write!(output, "你的落子 > ")?;
                output.flush()?;
                line.clear();
                if input.read_line(&mut line)? == 0 {
                    return Ok(());
                }
                let command = line.trim();
                if command.eq_ignore_ascii_case("q") {
                    return Ok(());
                }
                let Some(square) = parse_square(command) else {
                    writeln!(output, "请输入 A1–M13，例如 G7。")?;
                    continue;
                };
                match board.play(square) {
                    Ok(()) => break,
                    Err(MoveError::Occupied) => writeln!(output, "{square} 已有棋子。")?,
                    Err(MoveError::GameOver) => unreachable!("game outcome checked above"),
                }
            }
        } else {
            let result = search
                .best_move(&board, CELL_COUNT as u8, MOVE_TIME)
                .expect("a live board has a legal move");
            board
                .play(result.best_move)
                .expect("the engine returned a legal move");
            writeln!(
                output,
                "电脑落子 {}（深度 {}）",
                result.best_move, result.depth
            )?;
        }
    }
}

fn parse_square(input: &str) -> Option<Square> {
    let (col, row) = input.split_at_checked(1)?;
    let col = col.as_bytes()[0].to_ascii_uppercase().checked_sub(b'A')?;
    if row.starts_with('0') || !row.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Square::new(row.parse::<usize>().ok()?.checked_sub(1)?, usize::from(col))
}

fn print_board(board: &Board, output: &mut impl Write) -> io::Result<()> {
    write!(output, "  ")?;
    for col in 0..SIZE {
        write!(output, " {}", char::from(b'A' + col as u8))?;
    }
    writeln!(output)?;
    for row in 0..SIZE {
        write!(output, "{:2}", row + 1)?;
        for col in 0..SIZE {
            let square = Square::new(row, col).expect("coordinates are on the board");
            let symbol = board.stone_at(square).map_or('.', Player::symbol);
            write!(output, " {symbol}")?;
        }
        writeln!(output)?;
    }
    Ok(())
}
