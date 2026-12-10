use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{StatusCode, header};
use axum::response::Html;
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;

use wuziqi::board::{Board, CELL_COUNT, Outcome, Player, SIZE, Square};
use wuziqi::search::{
    best_move_with_root_preview, best_move_with_value_profiled, black_score_history,
};
use wuziqi::value::{DEFAULT_VALUE_PATH, ValueModel};

const MIN_TIME_MS: u64 = 1;
const MAX_TIME_MS: u64 = 60_000;

#[derive(Parser)]
#[command(about = "用浏览器测试五子棋引擎")]
struct Args {
    #[arg(long, default_value_t = 7878)]
    port: u16,
    #[arg(long, default_value = DEFAULT_VALUE_PATH)]
    value: PathBuf,
    #[arg(long, default_value_t = 500, value_parser = clap::value_parser!(u64).range(MIN_TIME_MS..=MAX_TIME_MS))]
    time_ms: u64,
    #[arg(long)]
    profile_vcf: bool,
    #[arg(long)]
    root_preview: bool,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Color {
    Black,
    White,
}

impl From<Color> for Player {
    fn from(color: Color) -> Player {
        match color {
            Color::Black => Player::Black,
            Color::White => Player::White,
        }
    }
}

impl From<Player> for Color {
    fn from(player: Player) -> Color {
        match player {
            Player::Black => Color::Black,
            Player::White => Color::White,
        }
    }
}

struct App {
    model: ValueModel,
    model_label: String,
    time_limit: Duration,
    profile_vcf: bool,
    root_preview: bool,
}

#[derive(Serialize)]
struct Settings {
    model_label: String,
    time_ms: u64,
    min_time_ms: u64,
    max_time_ms: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlayRequest {
    moves: Vec<u8>,
    human: Color,
    time_ms: Option<u64>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Live,
    Black,
    White,
    Draw,
}

impl From<Option<Outcome>> for Status {
    fn from(outcome: Option<Outcome>) -> Self {
        match outcome {
            None => Self::Live,
            Some(Outcome::Draw) => Self::Draw,
            Some(Outcome::Win(Player::Black)) => Self::Black,
            Some(Outcome::Win(Player::White)) => Self::White,
        }
    }
}

#[derive(Serialize)]
struct Reply {
    cell: u8,
    depth: u8,
    nodes: u64,
    time_ms: u64,
    elapsed_ms: f64,
    vcf_nodes: u64,
    vcf_ms: f64,
    vcf_probes: u64,
    vcf_repeats: u64,
    vcf_cache_hits: u64,
    root_preview_used: bool,
    root_preview_ms: f64,
}

#[derive(Serialize)]
struct Game {
    moves: Vec<u8>,
    turn: Color,
    status: Status,
    winning_cells: Vec<u8>,
    reply: Option<Reply>,
    scores: Vec<f32>,
}

#[derive(Serialize)]
struct ErrorMessage {
    message: &'static str,
}

type ApiError = (StatusCode, Json<ErrorMessage>);

fn api_error(status: StatusCode, message: &'static str) -> ApiError {
    (status, Json(ErrorMessage { message }))
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let model = ValueModel::load(&args.value)?;
    let app = Arc::new(App {
        model,
        model_label: model_label(&args.value),
        time_limit: Duration::from_millis(args.time_ms),
        profile_vcf: args.profile_vcf,
        root_preview: args.root_preview,
    });
    let routes = Router::new()
        .route(
            "/",
            get(|| async {
                Html(
                    include_str!("../assets/index.html")
                        .replace("{{board_size}}", &SIZE.to_string()),
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
                    include_str!("../assets/style.css"),
                )
            }),
        )
        .route(
            "/game.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../assets/game.js"),
                )
            }),
        )
        .route("/api/settings", get(settings))
        .route("/api/play", post(play))
        .layer(DefaultBodyLimit::max(4096))
        .with_state(app);
    let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, args.port)).await?;
    println!("五子棋 http://{}", listener.local_addr()?);
    axum::serve(listener, routes).await?;
    Ok(())
}

fn model_label(path: &Path) -> String {
    if let Some(round) = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        && round.starts_with("round-")
    {
        round.to_owned()
    } else {
        path.file_name().map_or_else(
            || "Value".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        )
    }
}

async fn settings(State(app): State<Arc<App>>) -> Json<Settings> {
    Json(Settings {
        model_label: app.model_label.clone(),
        time_ms: app.time_limit.as_millis() as u64,
        min_time_ms: MIN_TIME_MS,
        max_time_ms: MAX_TIME_MS,
    })
}

async fn play(
    State(app): State<Arc<App>>,
    Json(request): Json<PlayRequest>,
) -> Result<Json<Game>, ApiError> {
    tokio::task::spawn_blocking(move || play_position(&app, request))
        .await
        .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "引擎计算中断。"))?
        .map(Json)
}

fn play_position(app: &App, request: PlayRequest) -> Result<Game, ApiError> {
    let time_ms = request.time_ms.unwrap_or(app.time_limit.as_millis() as u64);
    if !(MIN_TIME_MS..=MAX_TIME_MS).contains(&time_ms) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "每手思考时间须为 1–60,000 毫秒。",
        ));
    }
    let mut board = Board::default();
    let mut moves = request.moves;
    if moves.len() > CELL_COUNT || board.play_path(&moves).is_none() {
        return Err(api_error(StatusCode::BAD_REQUEST, "棋谱包含无效落子。"));
    }
    let reply = if board.outcome().is_none() && board.to_move() != request.human.into() {
        let search = if app.root_preview {
            best_move_with_root_preview
        } else {
            best_move_with_value_profiled
        };
        let started = Instant::now();
        let result = search(
            &board,
            &app.model,
            CELL_COUNT as u8,
            Duration::from_millis(time_ms),
            app.profile_vcf,
        )
        .ok_or_else(|| api_error(StatusCode::INTERNAL_SERVER_ERROR, "引擎未返回落子。"))?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        board
            .play(result.best_move)
            .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "引擎返回了无效落子。"))?;
        let cell = square_index(result.best_move);
        moves.push(cell);
        Some(Reply {
            cell,
            depth: result.depth,
            nodes: result.nodes,
            time_ms,
            elapsed_ms,
            vcf_nodes: result.vcf_nodes,
            vcf_ms: result.vcf_time.as_secs_f64() * 1000.0,
            vcf_probes: result.vcf_probes,
            vcf_repeats: result.vcf_repeats,
            vcf_cache_hits: result.vcf_cache_hits,
            root_preview_used: result.root_preview_used,
            root_preview_ms: result.root_preview_time.as_secs_f64() * 1000.0,
        })
    } else {
        None
    };
    let winning_cells = match (board.outcome(), moves.last()) {
        (Some(Outcome::Win(player)), Some(&last)) => winning_cells(&board, last, player),
        _ => Vec::new(),
    };
    Ok(Game {
        scores: black_score_history(&app.model, &moves)
            .ok_or_else(|| api_error(StatusCode::INTERNAL_SERVER_ERROR, "局面评分失败。"))?,
        moves,
        turn: board.to_move().into(),
        status: board.outcome().into(),
        winning_cells,
        reply,
    })
}

fn square_index(square: Square) -> u8 {
    (square.row() * SIZE + square.col()) as u8
}

fn winning_cells(board: &Board, last: u8, winner: Player) -> Vec<u8> {
    let row = (last as usize / SIZE) as isize;
    let col = (last as usize % SIZE) as isize;
    let mut winning = Vec::new();
    for (dr, dc) in [(0, 1), (1, 0), (1, 1), (1, -1)] {
        let mut line = vec![last];
        for sign in [-1, 1] {
            for offset in 1..SIZE as isize {
                let r = (row + dr * offset * sign) as usize;
                let c = (col + dc * offset * sign) as usize;
                let Some(square) =
                    Square::new(r, c).filter(|&square| board.stone_at(square) == Some(winner))
                else {
                    break;
                };
                line.push(square_index(square));
            }
        }
        if line.len() >= 5 {
            winning.extend(line);
        }
    }
    winning.sort_unstable();
    winning.dedup();
    winning
}
