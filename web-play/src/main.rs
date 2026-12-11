use std::convert::Infallible;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures_util::stream;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, watch};

use wuziqi::board::{Board, CELL_COUNT, Outcome, Player, SIZE, Square};
use wuziqi::search::{SearchResult, SearchSession, black_score_history};
use wuziqi::value::{DEFAULT_VALUE_PATH, ValueModel};

const MIN_TIME_MS: u64 = 1;
const MAX_TIME_MS: u64 = 60_000;
const MAX_THREADS: u8 = 16;

#[derive(Parser)]
#[command(about = "用浏览器测试五子棋引擎")]
struct Args {
    #[arg(long, default_value_t = 7878)]
    port: u16,
    #[arg(long, default_value = DEFAULT_VALUE_PATH)]
    value: PathBuf,
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u64).range(MIN_TIME_MS..=MAX_TIME_MS))]
    time_ms: u64,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=MAX_THREADS as i64))]
    threads: u8,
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
    model: Arc<ValueModel>,
    cached_search: Mutex<Option<SearchSession<Arc<ValueModel>>>>,
    model_label: String,
    time_limit: Duration,
    threads: u8,
    search_slots: Arc<Semaphore>,
    profile_vcf: bool,
    root_preview: bool,
}

#[derive(Serialize)]
struct Settings {
    model_label: String,
    time_ms: u64,
    min_time_ms: u64,
    max_time_ms: u64,
    threads: u8,
    max_threads: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlayRequest {
    moves: Vec<u8>,
    human: Color,
    time_ms: Option<u64>,
    threads: Option<u8>,
    #[serde(default)]
    analysis: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnalysisRequest {
    moves: Vec<u8>,
    threads: Option<u8>,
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

#[derive(Clone, Serialize)]
struct Mate {
    winner: Color,
    plies: u8,
}

#[derive(Clone, Serialize)]
struct Reply {
    cell: u8,
    depth: u8,
    nodes: u64,
    nps: Option<u64>,
    time_ms: Option<u64>,
    elapsed_ms: f64,
    threads: u8,
    score: Option<f32>,
    mate: Option<Mate>,
    vcf_nodes: u64,
    vcf_ms: f64,
    vcf_probes: u64,
    vcf_repeats: u64,
    vcf_cache_hits: u64,
    transposition_hits: u64,
    previous_search_hits: u64,
    value_cache_hits: u64,
    root_preview_used: bool,
    root_preview_ms: f64,
}

impl Reply {
    fn from_search(
        result: SearchResult,
        side: Player,
        started: Instant,
        time_ms: Option<u64>,
        threads: u8,
    ) -> Self {
        let elapsed = started.elapsed().as_secs_f64();
        Self {
            cell: square_index(result.best_move),
            depth: result.depth,
            nodes: result.nodes,
            nps: (elapsed > 0.0).then(|| (result.nodes as f64 / elapsed).round() as u64),
            time_ms,
            elapsed_ms: elapsed * 1000.0,
            threads,
            score: result
                .outcome_score()
                .map(|score| if side == Player::Black { score } else { -score }),
            mate: result.mate(side).map(|(winner, plies)| Mate {
                winner: winner.into(),
                plies,
            }),
            vcf_nodes: result.vcf_nodes,
            vcf_ms: result.vcf_time.as_secs_f64() * 1000.0,
            vcf_probes: result.vcf_probes,
            vcf_repeats: result.vcf_repeats,
            vcf_cache_hits: result.vcf_cache_hits,
            transposition_hits: result.transposition_hits,
            previous_search_hits: result.previous_search_hits,
            value_cache_hits: result.value_cache_hits,
            root_preview_used: result.root_preview_used,
            root_preview_ms: result.root_preview_time.as_secs_f64() * 1000.0,
        }
    }
}

struct AnalysisStream {
    updates: watch::Receiver<Option<Reply>>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for AnalysisStream {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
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
        model: Arc::new(model),
        cached_search: Mutex::new(None),
        model_label: model_label(&args.value),
        time_limit: Duration::from_millis(args.time_ms),
        threads: args.threads,
        search_slots: Arc::new(Semaphore::new(usize::from(MAX_THREADS))),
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
        .route("/api/analysis", post(analyze))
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
        threads: app.threads,
        max_threads: MAX_THREADS,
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

async fn analyze(
    State(app): State<Arc<App>>,
    Json(request): Json<AnalysisRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let board = board_from_moves(&request.moves)?;
    if board.outcome().is_some() {
        return Err(api_error(StatusCode::BAD_REQUEST, "棋局已结束。"));
    }
    let threads = search_threads(&app, request.threads)?;
    let slots = Arc::clone(&app.search_slots)
        .acquire_many_owned(u32::from(threads))
        .await
        .map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "引擎不可用。"))?;
    let (sender, updates) = watch::channel(None);
    let cancelled = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&cancelled);
    tokio::task::spawn_blocking(move || {
        let _slots = slots;
        let mut session = SearchSession::new(Arc::clone(&app.model));
        let started = Instant::now();
        let publish = |result| {
            let _ = sender.send(Some(Reply::from_search(
                result,
                board.to_move(),
                started,
                None,
                threads,
            )));
        };
        if let Some(result) = session.analyze_parallel(
            &board,
            app.profile_vcf,
            app.root_preview,
            usize::from(threads),
            &stop,
            publish,
        ) {
            publish(result);
        }
    });
    let events = stream::unfold(AnalysisStream { updates, cancelled }, |mut state| async {
        state.updates.changed().await.ok()?;
        let reply = state
            .updates
            .borrow_and_update()
            .clone()
            .expect("published analysis");
        let event = Event::default()
            .json_data(reply)
            .expect("finite search statistics");
        Some((Ok::<_, Infallible>(event), state))
    });
    Ok(Sse::new(events).keep_alive(KeepAlive::default()))
}

fn board_from_moves(moves: &[u8]) -> Result<Board, ApiError> {
    let mut board = Board::default();
    if moves.len() > CELL_COUNT || board.play_path(moves).is_none() {
        return Err(api_error(StatusCode::BAD_REQUEST, "棋谱包含无效落子。"));
    }
    Ok(board)
}

fn search_threads(app: &App, threads: Option<u8>) -> Result<u8, ApiError> {
    let threads = threads.unwrap_or(app.threads);
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(api_error(StatusCode::BAD_REQUEST, "搜索线程数须为 1–16。"));
    }
    Ok(threads)
}

fn play_position(app: &App, request: PlayRequest) -> Result<Game, ApiError> {
    let time_ms = request.time_ms.unwrap_or(app.time_limit.as_millis() as u64);
    if !request.analysis && !(MIN_TIME_MS..=MAX_TIME_MS).contains(&time_ms) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "每手思考时间须为 1–60,000 毫秒。",
        ));
    }
    let mut moves = request.moves;
    let mut board = board_from_moves(&moves)?;
    let threads = search_threads(app, request.threads)?;
    if moves.is_empty() && !request.analysis {
        app.cached_search.lock().expect("search cache lock").take();
    }
    let reply = if !request.analysis
        && board.outcome().is_none()
        && board.to_move() != request.human.into()
    {
        let _slots = app
            .search_slots
            .try_acquire_many(u32::from(threads))
            .map_err(|_| {
                api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "引擎线程正忙，请稍后重试。",
                )
            })?;
        let side = board.to_move();
        let started = Instant::now();
        let mut session = app
            .cached_search
            .lock()
            .expect("search cache lock")
            .take()
            .unwrap_or_else(|| SearchSession::new(Arc::clone(&app.model)));
        let result = session
            .best_move_parallel(
                &board,
                CELL_COUNT as u8,
                Duration::from_millis(time_ms),
                app.profile_vcf,
                app.root_preview,
                usize::from(threads),
            )
            .ok_or_else(|| api_error(StatusCode::INTERNAL_SERVER_ERROR, "引擎未返回落子。"))?;
        let reply = Reply::from_search(result, side, started, Some(time_ms), threads);
        app.cached_search
            .lock()
            .expect("search cache lock")
            .replace(session);
        board
            .play(result.best_move)
            .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "引擎返回了无效落子。"))?;
        moves.push(reply.cell);
        Some(reply)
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
