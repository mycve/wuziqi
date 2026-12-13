use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ethnum::U256;

use crate::board::{Board, CELL_COUNT, Outcome, Player, Square, squares};
use crate::value::{ValueModel, ValuePosition};

pub mod threats;
mod vct;
use threats::{Priorities, ThreatTable};
pub use vct::{VctReview, VctWin, review_vct};

const MATE: i32 = 1_000_000;
const MATE_THRESHOLD: i32 = MATE - CELL_COUNT as i32;
const INFINITY: i32 = MATE + 1;
const VALUE_SCALE: f32 = 50.0;
const VCF_NODE_LIMIT: u8 = 24;
const VCF_MAX_FOURS: u8 = 3;
const ROOT_PREVIEW_REPLIES: usize = 4;
const ROOT_PREVIEW_LIMIT: Duration = Duration::from_millis(3);
/// Each cache table gets a 64 MiB budget. Transposition entries cost a
/// 64-byte exact key plus a 16-byte value plus hashbrown overhead (~82 B);
/// value-cache entries cost the key plus an 8-byte value (~73 B).
const CACHE_BUDGET: usize = 64 * 1024 * 1024;
const SEARCH_TABLE_LIMIT: usize = CACHE_BUDGET / 82;
const VALUE_TABLE_LIMIT: usize = CACHE_BUDGET / 73;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SearchResult {
    pub best_move: Square,
    pub depth: u8,
    pub score: Option<i32>,
    pub nodes: u64,
    pub vcf_nodes: u64,
    pub vcf_time: Duration,
    pub vcf_probes: u64,
    pub vcf_repeats: u64,
    pub vcf_cache_hits: u64,
    pub root_preview_used: bool,
    pub root_preview_time: Duration,
    pub transposition_hits: u64,
    pub previous_search_hits: u64,
    pub value_cache_hits: u64,
}

impl SearchResult {
    /// Return the search score on the same [-1, 1] scale as the Value curve.
    pub fn outcome_score(&self) -> Option<f32> {
        self.score
            .map(|score| (score as f32 / VALUE_SCALE).clamp(-1.0, 1.0))
    }

    /// Return the winning color and distance in plies for a mate score.
    pub fn mate(&self, side_to_move: Player) -> Option<(Player, u8)> {
        let score = self.score?;
        let magnitude = score.unsigned_abs();
        if !(MATE_THRESHOLD as u32..=MATE as u32).contains(&magnitude) {
            return None;
        }
        let winner = if score > 0 {
            side_to_move
        } else {
            side_to_move.opponent()
        };
        Some((winner, (MATE as u32 - magnitude) as u8))
    }
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry {
    depth: u8,
    use_base: bool,
    score: i32,
    bound: Bound,
    best_move: Square,
    generation: u32,
}

#[derive(Default)]
struct SearchCache {
    table: HashMap<[U256; 2], Entry>,
    values: HashMap<[U256; 2], (i32, u32, bool)>,
    generation: u32,
}

impl SearchCache {
    fn begin_search(&mut self, board: &Board) {
        if self.generation == u32::MAX {
            *self = Self::default();
        }
        // Keep positions that can still be reached from this root when space is tight.
        let root = board.key();
        let reachable =
            |key: &[U256; 2]| key[0] & root[0] == root[0] && key[1] & root[1] == root[1];
        if self.table.len() >= SEARCH_TABLE_LIMIT * 3 / 4 {
            let mut retained = 0;
            self.table.retain(|key, _| {
                if retained < SEARCH_TABLE_LIMIT / 2 && reachable(key) {
                    retained += 1;
                    true
                } else {
                    false
                }
            });
        }
        if self.values.len() >= VALUE_TABLE_LIMIT * 3 / 4 {
            let mut retained = 0;
            self.values.retain(|key, _| {
                if retained < VALUE_TABLE_LIMIT / 2 && reachable(key) {
                    retained += 1;
                    true
                } else {
                    false
                }
            });
        }
        self.generation += 1;
    }
}

fn score_to_table(score: i32, ply: i32) -> i32 {
    if score.abs() >= MATE_THRESHOLD {
        score + score.signum() * ply
    } else {
        score
    }
}

fn score_from_table(score: i32, ply: i32) -> i32 {
    score_to_table(score, -ply)
}

/// A dedicated Alpha-Beta search context keeps cached scores tied to one Value model.
pub struct SearchSession<M> {
    model: M,
    workers: Vec<SearchCache>,
}

#[derive(Clone, Copy)]
struct SearchControl<'a> {
    cancelled: &'a AtomicBool,
    progress: &'a (dyn Fn(usize, SearchResult) + Sync),
}

impl<M: Borrow<ValueModel>> SearchSession<M> {
    pub fn new(model: M) -> Self {
        Self {
            model,
            workers: Vec::new(),
        }
    }

    pub fn best_move(
        &mut self,
        board: &Board,
        max_depth: u8,
        time_limit: Duration,
    ) -> Option<SearchResult> {
        self.best_move_parallel(board, max_depth, time_limit, false, false, 1)
    }

    pub fn best_move_parallel(
        &mut self,
        board: &Board,
        max_depth: u8,
        time_limit: Duration,
        profile_vcf: bool,
        root_preview: bool,
        threads: usize,
    ) -> Option<SearchResult> {
        self.run(
            board,
            max_depth,
            time_limit,
            profile_vcf,
            root_preview,
            threads,
            None,
        )
    }

    /// Iterate to a proven result or full depth, or until the caller cancels.
    pub fn analyze_parallel(
        &mut self,
        board: &Board,
        profile_vcf: bool,
        root_preview: bool,
        threads: usize,
        cancelled: &AtomicBool,
        progress: impl Fn(SearchResult) + Sync,
    ) -> Option<SearchResult> {
        let updates = Mutex::new(vec![None; threads.max(1)]);
        let publish = |worker: usize, result| {
            let mut updates = updates.lock().expect("analysis progress lock");
            updates[worker] = Some(result);
            progress(
                updates
                    .iter()
                    .flatten()
                    .copied()
                    .reduce(merge_results)
                    .unwrap(),
            );
        };
        self.run(
            board,
            CELL_COUNT as u8,
            Duration::MAX,
            profile_vcf,
            root_preview,
            threads,
            Some(SearchControl {
                cancelled,
                progress: &publish,
            }),
        )
    }

    fn run(
        &mut self,
        board: &Board,
        max_depth: u8,
        time_limit: Duration,
        profile_vcf: bool,
        root_preview: bool,
        threads: usize,
        control: Option<SearchControl<'_>>,
    ) -> Option<SearchResult> {
        let threads = threads.max(1);
        if self.workers.len() < threads {
            self.workers.resize_with(threads, SearchCache::default);
        }
        search_parallel(
            board,
            self.model.borrow(),
            max_depth,
            time_limit,
            profile_vcf,
            root_preview,
            threads,
            Some(&mut self.workers[..threads]),
            control,
        )
    }
}

struct Search<'a> {
    started: Instant,
    time_limit: Duration,
    cancelled: Option<&'a AtomicBool>,
    cache: SearchCache,
    threats: ThreatTable,
    nodes: u64,
    vcf_nodes: u64,
    profile_vcf: bool,
    vcf_time: Duration,
    vcf_probes: u64,
    vcf_repeats: u64,
    vcf_cache_hits: u64,
    transposition_hits: u64,
    previous_search_hits: u64,
    value_cache_hits: u64,
    profiled_vcf: HashSet<[U256; 2]>,
    tactical_cache: HashMap<[U256; 2], Option<i32>>,
    root_preview: Option<[i32; CELL_COUNT]>,
    root_policy: Option<[f32; CELL_COUNT]>,
    partial_root: Option<Square>,
    use_base: bool,
    root_worker: usize,
}

struct TimedOut;

/// Return an immediate winning move, or the sole square that stops an immediate loss.
pub fn root_tactical_move(board: &Board) -> Option<Square> {
    if board.outcome().is_some() {
        return None;
    }
    let player = board.to_move();
    let threats = ThreatTable::new(board);
    if let Some(winning) = squares(threats.wins(player)).next() {
        return Some(winning);
    }
    let opposing = threats.wins(player.opponent());
    if opposing.count_ones() == 1 {
        squares(opposing).next()
    } else {
        None
    }
}

/// Candidate order at a fresh root, before a principal variation is available.
pub fn ordered_root_candidates(board: &Board) -> Vec<Square> {
    if board.outcome().is_some() {
        return Vec::new();
    }
    let threats = ThreatTable::new(board);
    let wins = threats.wins(board.to_move());
    if wins != U256::ZERO {
        return squares(wins).collect();
    }
    threats.moves(board.to_move(), None)
}

/// Show the initial candidate order including the same preview used for play.
pub fn preview_root_candidates(
    board: &Board,
    model: &ValueModel,
    time_limit: Duration,
) -> Vec<Square> {
    let mut order = ordered_root_candidates(board);
    let mut threats = ThreatTable::new(board);
    let mut state = model.position(board.clone());
    if let Some(scores) = probe_root(
        &mut state,
        &mut threats,
        (time_limit / 20).min(ROOT_PREVIEW_LIMIT),
    ) {
        order.sort_by_key(|&square| -scores[square.row() * crate::board::SIZE + square.col()]);
    }
    order
}

/// Search a copy of the board using one incrementally maintained Value position.
pub fn best_move_with_value(
    board: &Board,
    model: &ValueModel,
    max_depth: u8,
    time_limit: Duration,
) -> Option<SearchResult> {
    best_move_with_value_profiled(board, model, max_depth, time_limit, false)
}

/// Profile the leaf tactical phase when requested, including preparation and
/// incomplete probes. Value evaluation and main-tree search are outside it.
pub fn best_move_with_value_profiled(
    board: &Board,
    model: &ValueModel,
    max_depth: u8,
    time_limit: Duration,
    profile_vcf: bool,
) -> Option<SearchResult> {
    search_value(
        board,
        model,
        max_depth,
        time_limit,
        profile_vcf,
        false,
        None,
        None,
        None,
    )
}

/// Use a limited root-only lookahead to order the same legal moves.
pub fn best_move_with_root_preview(
    board: &Board,
    model: &ValueModel,
    max_depth: u8,
    time_limit: Duration,
    profile_vcf: bool,
) -> Option<SearchResult> {
    search_value(
        board,
        model,
        max_depth,
        time_limit,
        profile_vcf,
        true,
        None,
        None,
        None,
    )
}

/// Run independent Alpha-Beta workers with a common clock and different quiet root moves.
pub fn best_move_parallel(
    board: &Board,
    model: &ValueModel,
    max_depth: u8,
    time_limit: Duration,
    profile_vcf: bool,
    root_preview: bool,
    threads: usize,
) -> Option<SearchResult> {
    search_parallel(
        board,
        model,
        max_depth,
        time_limit,
        profile_vcf,
        root_preview,
        threads,
        None,
        None,
    )
}

fn search_parallel(
    board: &Board,
    model: &ValueModel,
    max_depth: u8,
    time_limit: Duration,
    profile_vcf: bool,
    root_preview: bool,
    threads: usize,
    mut caches: Option<&mut [SearchCache]>,
    control: Option<SearchControl<'_>>,
) -> Option<SearchResult> {
    if threads <= 1 {
        return search_value(
            board,
            model,
            max_depth,
            time_limit,
            profile_vcf,
            root_preview,
            None,
            caches.map(|workers| &mut workers[0]),
            control,
        );
    }
    let start = Instant::now();
    std::thread::scope(|scope| {
        let search = |worker, cache: Option<&mut SearchCache>| {
            search_value(
                board,
                model,
                max_depth,
                time_limit,
                profile_vcf,
                root_preview && worker == 0,
                Some((start, worker)),
                cache,
                control,
            )
        };
        let mut worker_caches = caches.as_deref_mut().into_iter().flatten();
        let main_cache = worker_caches.next();
        let helpers: Vec<_> = (1..threads)
            .map(|worker| {
                let cache = worker_caches.next();
                scope.spawn(move || search(worker, cache))
            })
            .collect();
        let mut best = search(0, main_cache)?;
        for helper in helpers {
            let Some(result) = helper.join().expect("Alpha-Beta worker panicked") else {
                continue;
            };
            best = merge_results(best, result);
        }
        Some(best)
    })
}

fn merge_results(best: SearchResult, result: SearchResult) -> SearchResult {
    let proven_win = |r: &SearchResult| r.score.filter(|&s| MATE - s <= i32::from(r.depth));
    let mut selected = if (proven_win(&result), result.depth) > (proven_win(&best), best.depth) {
        result
    } else {
        best
    };
    selected.nodes = best.nodes + result.nodes;
    selected.transposition_hits = best.transposition_hits + result.transposition_hits;
    selected.previous_search_hits = best.previous_search_hits + result.previous_search_hits;
    selected.value_cache_hits = best.value_cache_hits + result.value_cache_hits;
    selected.vcf_nodes = best.vcf_nodes + result.vcf_nodes;
    selected.vcf_probes = best.vcf_probes + result.vcf_probes;
    selected.vcf_repeats = best.vcf_repeats + result.vcf_repeats;
    selected.vcf_cache_hits = best.vcf_cache_hits + result.vcf_cache_hits;
    selected.vcf_time = best.vcf_time + result.vcf_time;
    selected.root_preview_used = best.root_preview_used;
    selected.root_preview_time = best.root_preview_time;
    selected
}

fn search_value(
    board: &Board,
    model: &ValueModel,
    max_depth: u8,
    time_limit: Duration,
    profile_vcf: bool,
    root_preview: bool,
    parallel: Option<(Instant, usize)>,
    mut cache: Option<&mut SearchCache>,
    control: Option<SearchControl<'_>>,
) -> Option<SearchResult> {
    if board.outcome().is_some() {
        return None;
    }
    let mut search = Search::new(board, time_limit, profile_vcf);
    search.cancelled = control.map(|control| control.cancelled);
    if let Some((start, worker)) = parallel {
        search.started = start;
        search.root_worker = worker;
    }
    let mut state = model.position(board.clone());
    let empty = state.board().empty();
    let player = board.to_move();
    if !search.should_stop()
        && search.threats.wins(player) == U256::ZERO
        && search.threats.wins(player.opponent()) == U256::ZERO
        && search.threats.fork_defenses(player.opponent()).is_none()
    {
        search.root_policy = state.evaluate_with_policy().map(|(_, policy)| policy);
    }
    let fallback = squares(search.threats.wins(player))
        .next()
        .or_else(|| {
            search.root_policy.as_ref().map(|policy| {
                search
                    .threats
                    .moves_from_policy(None, &search.threats.priorities(), policy)[0]
            })
        })
        .or_else(|| search.threats.moves(player, None).first().copied())?;
    if let Some(cache) = cache.as_deref_mut() {
        search.cache = std::mem::take(cache);
        search.cache.begin_search(board);
    }
    let mut result = SearchResult {
        best_move: fallback,
        depth: 0,
        score: None,
        nodes: 0,
        vcf_nodes: 0,
        vcf_time: Duration::ZERO,
        vcf_probes: 0,
        vcf_repeats: 0,
        vcf_cache_hits: 0,
        root_preview_used: false,
        root_preview_time: Duration::ZERO,
        transposition_hits: 0,
        previous_search_hits: 0,
        value_cache_hits: 0,
    };
    if root_preview && max_depth > 1 {
        let preview_start = Instant::now();
        search.root_preview = probe_root(
            &mut state,
            &mut search.threats,
            (time_limit / 20).min(ROOT_PREVIEW_LIMIT),
        );
        result.root_preview_used = search.root_preview.is_some();
        result.root_preview_time = preview_start.elapsed();
    }
    for depth in 1..=max_depth.min(empty.count_ones() as u8) {
        // 同一次迭代（含战术延伸）只用一种估值，不能让零窗靠另一套分数剪枝。
        search.use_base = depth > 1 && state.has_policy();
        let Ok((score, Some(square))) =
            search.negamax(&mut state, depth, 0, -INFINITY, INFINITY, None)
        else {
            // 首层尚未搜完时只采用已评估的最佳落点，不发布未完成的分数或深度。
            if depth == 1
                && let Some(square) = search.partial_root
            {
                result.best_move = square;
            }
            break;
        };
        result.best_move = square;
        result.depth = depth;
        result.score = Some(score);
        if let Some(control) = control {
            search.update_result(&mut result);
            (control.progress)(search.root_worker, result);
        }
        if MATE - score.abs() <= i32::from(depth) {
            break;
        }
    }
    search.update_result(&mut result);
    if let Some(cache) = cache {
        *cache = search.cache;
    }
    Some(result)
}

/// Evaluate each prefix of a game from Black's perspective. Use the same
/// bounded tactical probes and Value scale as the Alpha-Beta leaves.
pub fn black_score_history(model: &ValueModel, moves: &[u8]) -> Option<Vec<f32>> {
    let board = Board::default();
    let mut search = Search::new(&board, Duration::MAX, false);
    let mut state = model.position(board);
    let mut scores = Vec::with_capacity(moves.len() + 1);
    for cell in std::iter::once(None).chain(moves.iter().copied().map(Some)) {
        if let Some(cell) = cell {
            let cell = usize::from(cell);
            let square = Square::new(cell / crate::board::SIZE, cell % crate::board::SIZE)?;
            state.play_with_threats(square, &mut search.threats).ok()?;
        }
        let board = state.board();
        let score = match board.outcome() {
            Some(Outcome::Win(Player::Black)) => 1.0,
            Some(Outcome::Win(Player::White)) => -1.0,
            Some(Outcome::Draw) => 0.0,
            None => {
                let score = search.leaf(&state, 0).ok()? as f32 / VALUE_SCALE;
                score.clamp(-1.0, 1.0)
                    * if board.to_move() == Player::Black {
                        1.0
                    } else {
                        -1.0
                    }
            }
        };
        scores.push(score);
    }
    Some(scores)
}

fn probe_root(
    state: &mut ValuePosition<'_>,
    threats: &mut ThreatTable,
    limit: Duration,
) -> Option<[i32; CELL_COUNT]> {
    let board = state.board();
    let player = board.to_move();
    let opponent = player.opponent();
    if limit.is_zero()
        || board.outcome().is_some()
        || board.empty().count_ones() > CELL_COUNT as u32 - 3
        || threats.wins(player) != U256::ZERO
        || threats.wins(opponent) != U256::ZERO
    {
        return None;
    }
    let start = Instant::now();
    let opponents = threats.moves(opponent, None);
    let candidates: Vec<_> = board.legal_moves().collect();
    let mut scores = [0; CELL_COUNT];
    for square in candidates {
        if start.elapsed() >= limit {
            return None;
        }
        state
            .play_with_threats(square, threats)
            .expect("legal root preview move");
        let score = preview_reply(state, threats, player, square, &opponents);
        state
            .undo_with_threats(threats)
            .expect("restore root after preview");
        scores[square.row() * crate::board::SIZE + square.col()] = score;
    }
    (start.elapsed() < limit).then_some(scores)
}

fn preview_reply(
    state: &mut ValuePosition<'_>,
    threats: &mut ThreatTable,
    player: Player,
    square: Square,
    opponents: &[Square],
) -> i32 {
    if state.board().outcome() == Some(Outcome::Draw) {
        return 0;
    }
    let opponent = player.opponent();
    if threats.wins(opponent) != U256::ZERO {
        return -MATE;
    }
    let own_wins = threats.wins(player);
    if own_wins.count_ones() >= 2 || state.board().outcome() == Some(Outcome::Win(player)) {
        return MATE;
    }
    let replies = squares(own_wins).chain(
        opponents
            .iter()
            .copied()
            .filter(|&reply| own_wins == U256::ZERO && reply != square),
    );
    let mut worst = MATE;
    for reply in replies.take(ROOT_PREVIEW_REPLIES) {
        state
            .play_with_threats(reply, threats)
            .expect("legal preview reply");
        let score = if threats.wins(player) != U256::ZERO {
            MATE
        } else if threats.wins(opponent).count_ones() >= 2 {
            -MATE
        } else if state.board().outcome() == Some(Outcome::Draw) {
            0
        } else {
            let wdl = state.evaluate();
            ((wdl.win - wdl.loss) * 200.0).round() as i32
                + 3 * threats.fours(player).count_ones() as i32
                - 5 * threats.fours(opponent).count_ones() as i32
        };
        state
            .undo_with_threats(threats)
            .expect("restore preview reply");
        worst = worst.min(score);
    }
    worst
}

impl Search<'_> {
    fn new(board: &Board, time_limit: Duration, profile_vcf: bool) -> Self {
        Self {
            started: Instant::now(),
            time_limit,
            cancelled: None,
            cache: SearchCache::default(),
            threats: ThreatTable::new(board),
            nodes: 0,
            vcf_nodes: 0,
            profile_vcf,
            vcf_time: Duration::ZERO,
            vcf_probes: 0,
            vcf_repeats: 0,
            vcf_cache_hits: 0,
            transposition_hits: 0,
            previous_search_hits: 0,
            value_cache_hits: 0,
            profiled_vcf: HashSet::new(),
            tactical_cache: HashMap::new(),
            root_preview: None,
            root_policy: None,
            partial_root: None,
            use_base: false,
            root_worker: 0,
        }
    }

    fn should_stop(&self) -> bool {
        self.cancelled
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
            || self.started.elapsed() >= self.time_limit
    }

    fn update_result(&self, result: &mut SearchResult) {
        result.nodes = self.nodes;
        result.vcf_nodes = self.vcf_nodes;
        result.vcf_time = self.vcf_time;
        result.vcf_probes = self.vcf_probes;
        result.vcf_repeats = self.vcf_repeats;
        result.vcf_cache_hits = self.vcf_cache_hits;
        result.transposition_hits = self.transposition_hits;
        result.previous_search_hits = self.previous_search_hits;
        result.value_cache_hits = self.value_cache_hits;
    }

    fn vcf_step(&mut self, remaining: &mut u8) -> Result<bool, TimedOut> {
        if self.should_stop() {
            return Err(TimedOut);
        }
        if *remaining == 0 {
            return Ok(false);
        }
        *remaining -= 1;
        self.nodes += 1;
        self.vcf_nodes += 1;
        Ok(true)
    }

    fn vcf_attack(
        &mut self,
        attacker: Player,
        fours_left: u8,
        remaining: &mut u8,
    ) -> Result<Option<i32>, TimedOut> {
        let initial = *remaining;
        let mut budget = 0..initial;
        let win = self
            .threats
            .continuous_four_win(attacker, fours_left, &mut || {
                !self
                    .cancelled
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
                    && self.started.elapsed() < self.time_limit
                    && budget.next().is_some()
            });
        *remaining = budget.len() as u8;
        let nodes = u64::from(initial - *remaining);
        self.nodes += nodes;
        self.vcf_nodes += nodes;
        if self.should_stop() {
            return Err(TimedOut);
        }
        Ok(win.map(|(_, plies)| i32::from(plies)))
    }

    fn leaf(&mut self, state: &ValuePosition<'_>, ply: i32) -> Result<i32, TimedOut> {
        let player = state.board().to_move();
        if self.threats.wins(player) != U256::ZERO {
            return Ok(MATE - ply - 1);
        }
        let opposing_wins = self.threats.wins(player.opponent());
        if opposing_wins.count_ones() >= 2 {
            return Ok(-MATE + ply + 2);
        }
        if opposing_wins == U256::ZERO
            && self.threats.fours(player) == U256::ZERO
            && self.threats.fork_defenses(player.opponent()) == Some(U256::ZERO)
        {
            return Ok(-MATE + ply + 4);
        }
        if opposing_wins != U256::ZERO || self.threats.fours(player) != U256::ZERO {
            let key = state.board().key();
            if self.profile_vcf {
                self.vcf_probes += 1;
                self.vcf_repeats += u64::from(!self.profiled_vcf.insert(key));
            }
            let started = self.profile_vcf.then(Instant::now);
            let tactical = if let Some(&cached) = self.tactical_cache.get(&key) {
                self.vcf_cache_hits += 1;
                Ok(cached)
            } else {
                let mut remaining = VCF_NODE_LIMIT;
                let result = self.leaf_tactics(player, opposing_wins, &mut remaining);
                // A repeated probe uses the same node budget and move order.
                // Reuse its bounded result, including an inconclusive probe,
                // but leave wall-clock timeouts uncached.
                if let Ok(outcome) = result.as_ref()
                    && (outcome.is_some() || VCF_NODE_LIMIT - remaining >= 4)
                {
                    self.tactical_cache.insert(key, *outcome);
                }
                result
            };
            if let Some(started) = started {
                self.vcf_time += started.elapsed();
            }
            if let Some(score) = tactical? {
                // Cache scores relative to this position, not to the root ply.
                return Ok(score - score.signum() * ply);
            }
        }
        let key = state.board().key();
        let generation = self.cache.generation;
        // 跨手复用时同一局面可能移到首层，不能沿用之前的底座分。
        if let Some(&(score, stored, was_base)) = self.cache.values.get(&key)
            && self.use_base == was_base
        {
            self.value_cache_hits += 1;
            self.previous_search_hits += u64::from(stored != generation);
            return Ok(score);
        }
        let wdl = if self.use_base {
            state.base_value()
        } else {
            state.evaluate()
        };
        let score = (VALUE_SCALE * (wdl.win - wdl.loss)).round_ties_even() as i32;
        if self.cache.values.len() < VALUE_TABLE_LIMIT {
            self.cache
                .values
                .insert(key, (score, generation, self.use_base));
        }
        Ok(score)
    }

    fn leaf_tactics(
        &mut self,
        player: Player,
        mandatory_block: U256,
        remaining: &mut u8,
    ) -> Result<Option<i32>, TimedOut> {
        if let Some(distance) = self.vcf_attack(player, VCF_MAX_FOURS, remaining)? {
            return Ok(Some(MATE - distance));
        }
        if let Some(block) = squares(mandatory_block).next()
            && self.vcf_step(remaining)?
        {
            self.threats.change(block, player, true);
            let result = self.vcf_attack(player.opponent(), VCF_MAX_FOURS, remaining);
            self.threats.change(block, player, false);
            if let Some(distance) = result? {
                return Ok(Some(-MATE + 1 + distance));
            }
        }
        Ok(None)
    }

    fn defensive_leaf(
        &mut self,
        state: &mut ValuePosition<'_>,
        ply: i32,
        beta: i32,
    ) -> Result<i32, TimedOut> {
        let player = state.board().to_move();
        let opponent = player.opponent();
        if self.threats.wins(player) != U256::ZERO
            || self.threats.wins(opponent) != U256::ZERO
            || self.threats.fours(player) != U256::ZERO
        {
            return self.leaf(state, ply);
        }
        let Some(defenses) = self.threats.fork_defenses(opponent) else {
            return self.leaf(state, ply);
        };

        // A quiet stand-pat evaluation can miss an opponent fork that must
        // be blocked now. Without a counter-four there are at most three
        // defenses, so search one more ply only on those squares.
        let mut best = if state.board().empty() & !defenses != U256::ZERO {
            -MATE + ply + 4
        } else {
            -INFINITY
        };
        for square in squares(defenses) {
            if best >= beta {
                break;
            }
            if self.should_stop() {
                return Err(TimedOut);
            }
            self.nodes += 1;
            state
                .play_with_threats(square, &mut self.threats)
                .expect("legal fork defense");
            let child_score = if state.board().outcome() == Some(Outcome::Draw) {
                Ok(0)
            } else {
                self.leaf(state, ply + 1)
            };
            state
                .undo_with_threats(&mut self.threats)
                .expect("restore leaf after fork defense");
            best = best.max(-child_score?);
        }
        Ok(best)
    }

    fn negamax(
        &mut self,
        state: &mut ValuePosition<'_>,
        depth: u8,
        ply: i32,
        mut alpha: i32,
        beta: i32,
        parent_priority: Option<(&Priorities, Square)>,
    ) -> Result<(i32, Option<Square>), TimedOut> {
        if self.should_stop() {
            return Err(TimedOut);
        }
        self.nodes += 1;
        let board = state.board();
        match board.outcome() {
            Some(Outcome::Win(player)) => {
                let score = MATE - ply;
                return Ok((
                    if player == board.to_move() {
                        score
                    } else {
                        -score
                    },
                    None,
                ));
            }
            Some(Outcome::Draw) => return Ok((0, None)),
            None => {}
        }

        if depth == 0 {
            // A position has the same ply in every iteration, so the table has no deeper result here.
            return self
                .defensive_leaf(state, ply, beta)
                .map(|score| (score, None));
        }
        let key = board.key();
        let generation = self.cache.generation;
        let previous = self.cache.table.get(&key).copied().map(|mut entry| {
            self.previous_search_hits += u64::from(entry.generation != generation);
            entry.score = score_from_table(entry.score, ply);
            entry
        });
        // 悔棋后旧根可能成为内部节点。异头的最佳着仍可排序，但分数不能截断搜索。
        if let Some(entry) = previous.filter(|e| e.depth >= depth && e.use_base == self.use_base) {
            let usable = match entry.bound {
                Bound::Exact => true,
                Bound::Lower => entry.score >= beta,
                Bound::Upper => entry.score <= alpha,
            };
            let full =
                !state.has_policy() || beta - alpha == 1 || matches!(entry.bound, Bound::Exact);
            if full && usable && (ply != 0 || entry.generation == generation) {
                self.transposition_hits += 1;
                return Ok((entry.score, Some(entry.best_move)));
            }
        }

        let player = board.to_move();
        if let Some(square) = squares(self.threats.wins(player)).next() {
            return Ok((MATE - ply - 1, Some(square)));
        }
        let opposing_wins = self.threats.wins(player.opponent());
        if opposing_wins.count_ones() >= 2 {
            return Ok((-MATE + ply + 2, squares(opposing_wins).next()));
        }
        let fork_defenses = if opposing_wins == U256::ZERO {
            self.threats
                .fork_defenses(player.opponent())
                .map(|blocks| blocks | self.threats.fours(player))
        } else {
            None
        };
        if fork_defenses == Some(U256::ZERO) {
            return Ok((-MATE + ply + 4, board.legal_moves().next()));
        }
        let original_alpha = alpha;
        let current_priorities = (opposing_wins == U256::ZERO).then(|| match parent_priority {
            Some((priorities, square)) => {
                self.threats
                    .priorities_from_parent(priorities, square, player.opponent())
            }
            None => self.threats.priorities(),
        });
        let previous_move = previous.map(|entry| entry.best_move);
        let mut moves = match &current_priorities {
            Some(priorities) if ply == 0 && self.root_policy.is_some() => {
                self.threats.moves_from_policy(
                    previous_move,
                    priorities,
                    self.root_policy.as_ref().unwrap(),
                )
            }
            Some(priorities) => self
                .threats
                .moves_from_priorities(previous_move, priorities),
            None => self.threats.moves(player, previous_move),
        };
        if ply == 0
            && (self.root_preview.is_some() || (depth > 1 && !self.tactical_cache.is_empty()))
        {
            moves.sort_by_key(|square| {
                let mut child = key;
                child[player as usize] |= square.bit();
                let lost = self
                    .tactical_cache
                    .get(&child)
                    .is_some_and(|result| result.is_some_and(|score| score > 0));
                let preview = self.root_preview.as_ref().map_or(0, |scores| {
                    scores[square.row() * crate::board::SIZE + square.col()]
                });
                (
                    lost,
                    previous.is_none_or(|entry| entry.best_move != *square),
                    -preview,
                )
            });
        }
        let known_loss = fork_defenses
            .and_then(|defenses| {
                moves
                    .iter()
                    .find(|square| defenses & square.bit() == U256::ZERO)
            })
            .copied();
        if let Some(defenses) = fork_defenses {
            moves.retain(|square| defenses & square.bit() != U256::ZERO);
        }
        if ply == 0
            && self.root_worker != 0
            && previous_move.is_none()
            && opposing_wins == U256::ZERO
            && fork_defenses.is_none()
            && self.threats.fours(player) == U256::ZERO
        {
            let width = moves.len().min(16);
            if width > 1 {
                moves[..width].rotate_left(self.root_worker % width);
            }
        }
        // An ignored move loses in four plies. Keep one such move available
        // if none of the searched defenses can delay the loss.
        let mut best_score = known_loss.map_or(-INFINITY, |_| -MATE + ply + 4);
        let mut best_move = known_loss.unwrap_or_else(|| moves[0]);
        if best_score >= beta {
            return Ok((best_score, Some(best_move)));
        }
        alpha = alpha.max(best_score);
        let must_defend = opposing_wins != U256::ZERO || fork_defenses.is_some();
        let full_depth_moves = if must_defend {
            moves.len()
        } else if ply == 0 && depth >= 4 {
            16
        } else if ply != 0 && depth >= 3 {
            8
        } else {
            moves.len()
        };
        // 零窗与全窗给相同的候选宽度和延迟降深门槛，强防保留全部解法。
        let quiet_limit = if must_defend {
            moves.len()
        } else if ply == 0 {
            if depth >= 3 { 24 } else { moves.len() }
        } else {
            12
        };
        let tactical_moves = if full_depth_moves.min(quiet_limit) < moves.len() {
            self.threats.fours(player) | self.threats.fours(player.opponent())
        } else {
            U256::ZERO
        };
        for (index, square) in moves.into_iter().enumerate() {
            let tactical = tactical_moves & square.bit() != U256::ZERO;
            // Keep looking for a defence while all searched moves lead to mate.
            if index >= quiet_limit
                && !tactical
                && alpha.abs() < MATE_THRESHOLD
                && best_score > -MATE_THRESHOLD
            {
                continue;
            }
            state
                .play_with_threats(square, &mut self.threats)
                .expect("search generated a legal move");
            let parent = current_priorities
                .as_ref()
                .map(|priorities| (priorities, square));
            let reduced = if index >= full_depth_moves && alpha.abs() < MATE_THRESHOLD && !tactical
            {
                // The null window only asks whether the move can exceed alpha.
                // Verify a promising reduced result at the original depth.
                match self.negamax(state, depth - 2, ply + 1, -alpha - 1, -alpha, parent) {
                    Ok((score, _)) if -score > alpha || score.abs() >= MATE_THRESHOLD => None,
                    result => Some(result),
                }
            } else {
                None
            };
            let child = reduced.unwrap_or_else(|| {
                if index == 0 || beta - alpha == 1 || depth == 1 {
                    self.negamax(state, depth - 1, ply + 1, -beta, -alpha, parent)
                } else {
                    // A unit window tests whether this move can improve alpha.
                    match self.negamax(state, depth - 1, ply + 1, -alpha - 1, -alpha, parent) {
                        Ok((score, _)) if alpha < -score && -score < beta => {
                            self.negamax(state, depth - 1, ply + 1, -beta, -alpha, parent)
                        }
                        result => result,
                    }
                }
            });
            state
                .undo_with_threats(&mut self.threats)
                .expect("a search move was made");
            let score = -child?.0;
            if score > best_score {
                best_score = score;
                best_move = square;
            }
            if ply == 0 && depth == 1 {
                self.partial_root = Some(best_move);
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score <= original_alpha {
            Bound::Upper
        } else {
            Bound::Exact
        };
        if previous.is_none_or(|entry| entry.depth <= depth)
            && (generation == 0
                || previous.is_some()
                || self.cache.table.len() < SEARCH_TABLE_LIMIT)
        {
            self.cache.table.insert(
                key,
                Entry {
                    depth,
                    use_base: self.use_base,
                    score: score_to_table(best_score, ply),
                    bound,
                    best_move,
                    generation,
                },
            );
        }
        Ok((best_score, Some(best_move)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::SIZE;

    #[test]
    fn cached_mate_distance_follows_the_current_root() {
        for sign in [-1, 1] {
            let at_old_root = sign * (MATE - 7);
            let stored = score_to_table(at_old_root, 2);
            assert_eq!(score_from_table(stored, 2), at_old_root);
            assert_eq!(score_from_table(stored, 0), sign * (MATE - 5));
        }
        assert_eq!(score_from_table(score_to_table(23, 2), 0), 23);
    }

    fn position(black: &[(usize, usize)], white: &[(usize, usize)]) -> Board {
        let mut board = Board::default();
        for (index, &(row, col)) in black.iter().enumerate() {
            board.play(Square::new(row, col).unwrap()).unwrap();
            if let Some(&(row, col)) = white.get(index) {
                board.play(Square::new(row, col).unwrap()).unwrap();
            }
        }
        board
    }

    fn neutral_model() -> ValueModel {
        ValueModel::neutral()
    }

    #[test]
    fn value14_null_window_matches_full_leaf_and_reuses_its_score() {
        // I7 F7 B6 E8 H6，轮白。先做零窗试探，避免全窗缓存掩盖估值差异。
        let board = position(&[(6, 8), (5, 1), (5, 7)], &[(6, 5), (7, 4)]);
        let model = ValueModel::load(crate::value::DEFAULT_VALUE_PATH).unwrap();
        let mut state = model.position(board.clone());
        let mut cold = search(&board, Duration::MAX);
        for use_base in [false, true, false] {
            cold.use_base = use_base;
            let wdl = if use_base {
                state.base_value()
            } else {
                state.evaluate()
            };
            let expected = (VALUE_SCALE * (wdl.win - wdl.loss)).round_ties_even() as i32;
            for (alpha, beta) in [(expected - 1, expected), (-INFINITY, INFINITY)] {
                let result = cold.negamax(&mut state, 0, 0, alpha, beta, None);
                assert_eq!(result.ok(), Some((expected, None)));
            }
        }
        assert_eq!(cold.value_cache_hits, 3);
        assert_eq!(cold.previous_search_hits, 0);
        assert!(
            cold.negamax(&mut state, 1, 0, -INFINITY, INFINITY, None)
                .is_ok()
        );
        cold.use_base = true;
        assert!(
            cold.negamax(&mut state, 1, 1, -INFINITY, INFINITY, None)
                .is_ok()
        );
        assert_eq!(cold.transposition_hits, 0);
    }

    #[test]
    fn a_played_variation_keeps_entries_for_the_next_turn() {
        let model = neutral_model();
        let mut session = SearchSession::new(&model);
        let mut board = position(&[(6, 6)], &[(6, 7)]);
        let budget = Duration::from_secs(3);
        let root = session.best_move(&board, 4, budget).unwrap();
        assert_eq!(root.previous_search_hits, 0);
        board.play(root.best_move).unwrap();
        let reply = best_move_with_value(&board, &model, 3, budget).unwrap();
        board.play(reply.best_move).unwrap();

        let cold = best_move_with_value(&board, &model, 2, budget).unwrap();
        let warm = session.best_move(&board, 2, budget).unwrap();
        assert_eq!(warm.score, cold.score);
        assert!(warm.previous_search_hits > 0);
        assert!(warm.value_cache_hits > 0 || warm.transposition_hits > 0);
    }

    #[test]
    fn analysis_publishes_completed_depth_and_can_be_cancelled() {
        let model = neutral_model();
        let board = position(&[(6, 6)], &[(6, 7)]);
        let cancelled = AtomicBool::new(false);
        let updates = Mutex::new(Vec::new());
        let result = SearchSession::new(&model)
            .analyze_parallel(&board, false, false, 1, &cancelled, |result| {
                updates.lock().unwrap().push(result);
                cancelled.store(true, Ordering::Relaxed);
            })
            .unwrap();
        let updates = updates.into_inner().unwrap();
        assert_eq!(updates, [result]);
        assert_eq!(result.depth, 1);
        assert!(result.nodes > 0);
    }

    #[test]
    fn root_tactics_prioritize_winning_and_only_force_a_single_block() {
        let choose = |path: &[u8]| {
            let mut board = Board::default();
            board.play_path(path).unwrap();
            root_tactical_move(&board).map(|square| square.row() * SIZE + square.col())
        };
        assert_eq!(choose(&[]), None);
        assert_eq!(choose(&[0, 13, 1, 15, 2, 17, 3]), Some(4));
        assert_eq!(choose(&[1, 13, 2, 14, 3, 15, 4]), None);
        assert_eq!(choose(&[0, 13, 1, 14, 2, 15, 3, 16]), Some(4));
        assert_eq!(choose(&[0, 13, 1, 14, 2, 15, 3, 16, 4]), None);
    }

    fn search(board: &Board, time_limit: Duration) -> Search<'static> {
        Search::new(board, time_limit, false)
    }

    #[test]
    fn independent_open_four_threats_are_lost_without_a_counter_four() {
        let black = [(3, 5), (3, 6), (3, 7), (9, 5), (9, 6), (9, 7), (0, 0)];
        let scattered = [(0, 3), (0, 7), (0, 11), (12, 2), (12, 6), (12, 10)];
        let counter = [(12, 5), (12, 6), (12, 7), (0, 3), (0, 7), (0, 11)];
        let model = neutral_model();
        let lost = position(&black, &scattered);
        let result = best_move_with_value(&lost, &model, 1, Duration::from_secs(1)).unwrap();
        assert_eq!(result.score, Some(-MATE + 4));
        assert_eq!(result.nodes, 1);

        let defended = position(&black, &counter);
        let result = best_move_with_value(&defended, &model, 3, Duration::from_secs(1)).unwrap();
        assert_eq!(result.score, Some(MATE - 3));
        assert_eq!(result.best_move.row(), 12);
    }

    #[test]
    fn defensive_leaf_searches_the_two_blocks_and_restores_the_position() {
        let board = position(&[(6, 5), (6, 6), (6, 7)], &[(0, 0), (12, 12)]);
        let model = neutral_model();
        let mut search = search(&board, Duration::from_secs(1));
        let mut state = model.position(board.clone());
        let original_forks = search.threats.fork_defenses(Player::Black);
        assert!(matches!(
            search.defensive_leaf(&mut state, 0, INFINITY),
            Ok(0)
        ));
        assert_eq!(search.nodes - search.vcf_nodes, 2);
        assert_eq!(state.board().cells(), board.cells());
        assert_eq!(search.threats.fork_defenses(Player::Black), original_forks);
    }

    #[test]
    fn score_history_keeps_blacks_perspective_for_forced_and_finished_games() {
        let model = neutral_model();
        let black = [1, 26, 2, 28, 3, 30, 4, 32, 0];
        let white = [26, 1, 28, 2, 30, 3, 32, 4, 34, 0];
        let scores = black_score_history(&model, &black).unwrap();
        assert_eq!(scores.len(), black.len() + 1);
        assert_eq!(scores[0], 0.0);
        assert_eq!(scores[7..], [1.0, 1.0, 1.0]);
        assert_eq!(
            black_score_history(&model, &black[..7]).unwrap(),
            scores[..8]
        );
        let scores = black_score_history(&model, &white).unwrap();
        assert_eq!(scores[8..], [-1.0, -1.0, -1.0]);
        assert!(black_score_history(&model, &[0, 0]).is_none());

        // Alternating rows of paired colors keep every line shorter than five.
        let (black, white): (Vec<u8>, Vec<u8>) = (0..CELL_COUNT as u8)
            .partition(|&cell| (usize::from(cell) / SIZE + usize::from(cell) % SIZE / 2) % 2 == 0);
        let mut white = white.into_iter();
        let draw: Vec<_> = black
            .into_iter()
            .flat_map(|cell| std::iter::once(cell).chain(white.next()))
            .collect();
        let mut board = Board::default();
        assert!(board.play_path(&draw).is_some());
        assert_eq!(board.outcome(), Some(Outcome::Draw));
        assert_eq!(
            black_score_history(&model, &draw).unwrap().last(),
            Some(&0.0)
        );
    }

    const ATTACK: [(usize, usize); 6] = [(6, 1), (6, 2), (6, 4), (4, 3), (5, 3), (6, 3)];
    const QUIET_REPLY: [(usize, usize); 5] = [(6, 0), (0, 0), (0, 2), (0, 4), (0, 6)];

    #[test]
    fn leaf_proves_a_two_four_win_and_checks_the_forced_defence() {
        let model = neutral_model();
        let before = model.position(position(&ATTACK[..5], &QUIET_REPLY));
        let mut attack = search(before.board(), Duration::from_secs(1));
        assert_eq!(attack.leaf(&before, 0).ok(), Some(MATE - 5));
        let after = model.position(position(&ATTACK, &QUIET_REPLY));
        let mut defence = search(after.board(), Duration::from_secs(1));
        assert_eq!(defence.leaf(&after, 1).ok(), Some(-MATE + 5));
        assert!(attack.vcf_nodes > 0 && defence.vcf_nodes > 0);
    }

    #[test]
    fn tactical_leaf_cache_reuses_root_independent_mate_distance() {
        let model = neutral_model();
        let state = model.position(position(&ATTACK[..5], &QUIET_REPLY));
        let mut search = search(state.board(), Duration::from_secs(1));
        assert_eq!(search.leaf(&state, 2).ok(), Some(MATE - 7));
        let vcf_nodes = search.vcf_nodes;
        assert_eq!(search.leaf(&state, 6).ok(), Some(MATE - 11));
        assert_eq!(search.vcf_nodes, vcf_nodes);
        assert_eq!(search.vcf_cache_hits, 1);
    }

    #[test]
    fn root_preview_preserves_every_candidate_and_restores_the_board() {
        let model = neutral_model();
        let mut board = Board::default();
        board.play_path(&[73, 97, 59]).unwrap();
        let mut state = model.position(board.clone());
        let mut threats = ThreatTable::new(&board);
        let start = state.evaluate();
        assert!(probe_root(&mut state, &mut threats, Duration::from_secs(1)).is_some());
        assert_eq!(state.board().cells(), board.cells());
        assert_eq!(state.evaluate(), start);
        assert_eq!(
            threats.moves(board.to_move(), None),
            ordered_root_candidates(&board)
        );
        let sorted_by_index = |mut candidates: Vec<Square>| {
            candidates.sort_by_key(|square| (square.row(), square.col()));
            candidates
        };
        assert_eq!(
            sorted_by_index(preview_root_candidates(
                &board,
                &model,
                Duration::from_secs(1)
            )),
            sorted_by_index(ordered_root_candidates(&board)),
        );
        assert_eq!(
            preview_root_candidates(&board, &model, Duration::ZERO),
            ordered_root_candidates(&board),
        );
    }

    #[test]
    fn mandatory_block_can_win_by_creating_a_counter_four() {
        let model = neutral_model();
        let board = position(&ATTACK, &[(6, 0), (3, 5), (4, 5), (5, 5), (0, 0)]);
        let state = model.position(board.clone());
        assert_eq!(
            search(&board, Duration::from_secs(1)).leaf(&state, 0).ok(),
            Some(MATE - 3)
        );
        let result = best_move_with_value(&board, &model, 3, Duration::ZERO).unwrap();
        assert_eq!(result.best_move, Square::new(6, 5).unwrap());
        assert_eq!((result.depth, result.vcf_nodes), (0, 0));
    }

    #[test]
    fn vcf_exhaustion_is_inconclusive_and_deadline_does_not_change_the_board() {
        let model = neutral_model();
        let state = model.position(position(&ATTACK[..5], &QUIET_REPLY));
        let board = state.board();
        let cells = board.cells();
        let wdl = state.evaluate();
        let result = search(board, Duration::from_secs(1)).vcf_attack(
            board.to_move(),
            VCF_MAX_FOURS,
            &mut 0,
        );
        assert_eq!(result.ok(), Some(None));
        assert!(search(board, Duration::ZERO).leaf(&state, 0).is_err());
        assert_eq!(state.board().cells(), cells);
        assert_eq!(state.evaluate(), wdl);
    }
}
