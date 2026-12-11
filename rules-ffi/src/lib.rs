mod arena;
mod puct;

use std::mem::{MaybeUninit, size_of};
use std::ptr;
use std::slice;

use wuziqi::board::{Board, CELL_COUNT, Outcome, Player, SIZE, Square};
use wuziqi::search::threats::{THREAT_FEATURE_COUNT, ThreatTable};
use wuziqi::search::{
    POLICY_WEIGHTS, PolicyPatterns, SamplingProof, SamplingTactics, SparsePolicy,
    VECTOR_POLICY_WEIGHTS, review_vct, root_tactical_move,
};
use wuziqi::value::{VALUE_WINDOW_COUNT, ValueCodes};

use puct::{Evaluation, PlayWeights, SearchParameters, Tree, VisitRow};

const ABI_VERSION: u32 = 14;
const INVALID_PATH: u8 = 255;

/// Try sampled moves in order, using a shared tactical budget. Input and output
/// are disjoint buffers of `count` bytes; the path contains `len` readable bytes.
///
/// # Safety
/// The three buffers must be valid for their declared lengths and not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_sampling_proofs(
    path: *const u8,
    len: u32,
    candidates: *const u8,
    output: *mut u8,
    count: u32,
    nodes: u8,
    micros: u32,
    stop_at_escape: bool,
) -> bool {
    if path.is_null()
        || candidates.is_null()
        || output.is_null()
        || len as usize > CELL_COUNT
        || count == 0
        || count as usize > CELL_COUNT
    {
        return false;
    }
    let mut board = Board::default();
    if board
        .play_path(unsafe { slice::from_raw_parts(path, len as usize) })
        .is_none()
        || board.outcome().is_some()
    {
        return false;
    }
    let mut tactics = SamplingTactics::new(
        &board,
        nodes,
        std::time::Duration::from_micros(micros.into()),
    );
    let candidates = unsafe { slice::from_raw_parts(candidates, count as usize) };
    let output = unsafe { slice::from_raw_parts_mut(output, count as usize) };
    output.fill(2);
    for (&cell, proof) in candidates.iter().zip(output) {
        let cell = usize::from(cell);
        let Some(square) = Square::new(cell / SIZE, cell % SIZE) else {
            return false;
        };
        if board.stone_at(square).is_some() {
            return false;
        }
        *proof = match tactics.check(square) {
            SamplingProof::NoLossProven => 0,
            SamplingProof::ForcedLoss => 1,
            SamplingProof::BudgetExhausted => 2,
        };
        if *proof == 2 || (stop_at_escape && *proof == 0) {
            break;
        }
    }
    true
}

#[repr(C)]
pub struct VctResult {
    action: u32,
    candidate_plies: u32,
    verified_plies: u32,
    search_nodes: u32,
    verification_nodes: u32,
}

/// Review a possible win for the current player on a legal live position.
///
/// # Safety
/// The path must contain `len` readable bytes, and output must be writable.
/// The input and output buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_review_vct(
    path: *const u8,
    len: u32,
    nodes: u32,
    micros: u32,
    output: *mut VctResult,
) -> bool {
    if path.is_null() || output.is_null() || len as usize > CELL_COUNT {
        return false;
    }
    let mut board = Board::default();
    if board
        .play_path(unsafe { slice::from_raw_parts(path, len as usize) })
        .is_none()
        || board.outcome().is_some()
    {
        return false;
    }
    let result = review_vct(
        &board,
        nodes,
        std::time::Duration::from_micros(micros.into()),
    );
    let (action, candidate_plies) =
        result
            .candidate
            .map_or((u32::from(INVALID_PATH), 0), |candidate| {
                (
                    (candidate.first.row() * SIZE + candidate.first.col()) as u32,
                    u32::from(candidate.plies),
                )
            });
    unsafe {
        output.write(VctResult {
            action,
            candidate_plies,
            verified_plies: result.verified_plies.map_or(0, u32::from),
            search_nodes: result.search_nodes,
            verification_nodes: result.verification_nodes,
        });
    }
    true
}

#[repr(C)]
pub struct RulePath {
    slot: u32,
    len: u32,
    moves: [u8; CELL_COUNT],
}

#[repr(C)]
pub struct RulePosition {
    cells: [u8; CELL_COUNT],
    outcome: u8,
    to_move: u8,
    required_block: u8,
    codes: [i32; VALUE_WINDOW_COUNT],
    priors: [f32; CELL_COUNT],
    threats: [u8; THREAT_FEATURE_COUNT],
}

const _: () = assert!(
    size_of::<RulePath>() == 180
        && size_of::<RulePosition>() == 5108
        && size_of::<VisitRow>() == 680
);

#[derive(Default)]
struct Slot {
    board: Board,
    value_codes: ValueCodes,
    sparse: Option<SparsePolicy>,
    value_threats: Option<Box<ThreatTable>>,
}

impl Slot {
    fn play_path(&mut self, path: &[u8]) -> Option<()> {
        self.board.play_path_with(path, |square, player, placed| {
            self.value_codes.change(square, player, placed);
            if let Some(policy) = &mut self.sparse {
                policy.change(square, player, placed);
            }
            if let Some(threats) = &mut self.value_threats {
                threats.change(square, player, placed);
            }
        })
    }

    fn position(&self, weights: &[f32], use_threats: bool) -> RulePosition {
        let outcome = match self.board.outcome() {
            None => 0,
            Some(Outcome::Win(Player::Black)) => 1,
            Some(Outcome::Win(Player::White)) => 2,
            Some(Outcome::Draw) => 3,
        };
        let to_move = self.board.to_move();
        let cells = self.board.cells();
        let sparse = self.sparse.as_ref().filter(|_| outcome == 0);
        RulePosition {
            cells,
            outcome,
            to_move: if to_move == Player::Black { 1 } else { 2 },
            required_block: sparse
                .and_then(|policy| policy.required_block(to_move))
                .unwrap_or(INVALID_PATH),
            codes: if outcome == 0 {
                self.value_codes.for_player(to_move)
            } else {
                [0; VALUE_WINDOW_COUNT]
            },
            priors: sparse.map_or([0.0; CELL_COUNT], |policy| {
                policy.priors(&cells, to_move, weights)
            }),
            threats: if !use_threats || outcome != 0 {
                [0; THREAT_FEATURE_COUNT]
            } else if let Some(policy) = sparse {
                policy.threat_counts(to_move)
            } else {
                self.value_threats
                    .as_ref()
                    .expect("Value threat table enabled")
                    .feature_counts(to_move)
            },
        }
    }
}

struct Pending {
    tree: usize,
    cells: [u8; CELL_COUNT],
    candidates: Option<Vec<u8>>,
}

fn tactical_candidates(slot: &Slot) -> Option<Vec<u8>> {
    slot.value_threats
        .as_ref()?
        .tactical_candidates(slot.board.to_move())
        .map(|moves| {
            moves
                .map(|square| (square.row() * SIZE + square.col()) as u8)
                .collect()
        })
}

pub struct Rules {
    boards: Vec<Slot>,
    trees: Vec<Tree>,
    pending: Vec<Pending>,
    weights: Vec<f32>,
    use_threats: bool,
}

#[unsafe(no_mangle)]
pub extern "C" fn wuziqi_rules_version() -> u32 {
    ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn wuziqi_rules_create(slots: u32) -> *mut Rules {
    let mut boards = Vec::new();
    if slots == 0 || boards.try_reserve_exact(slots as usize).is_err() {
        return ptr::null_mut();
    }
    boards.resize_with(slots as usize, Slot::default);
    Box::into_raw(Box::new(Rules {
        boards,
        trees: Vec::new(),
        pending: Vec::new(),
        weights: Vec::new(),
        use_threats: false,
    }))
}

/// Install one independent sparse policy before searching.
///
/// # Safety
/// The handle must be live and exclusive. Weights must hold `count` readable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_sparse_policy(
    handle: *mut Rules,
    weights: *const f32,
    count: u32,
) -> bool {
    if handle.is_null()
        || weights.is_null()
        || !matches!(count as usize, POLICY_WEIGHTS | VECTOR_POLICY_WEIGHTS)
    {
        return false;
    }
    let weights = unsafe { slice::from_raw_parts(weights, count as usize) };
    if weights
        .iter()
        .any(|weight| !weight.is_finite() || weight.abs() > 100.0)
    {
        return false;
    }
    let rules = unsafe { &mut *handle };
    rules.weights = weights.to_vec();
    for slot in &mut rules.boards {
        slot.sparse = Some(SparsePolicy::new(&slot.board));
        slot.value_threats = None;
    }
    true
}

/// # Safety
/// The handle must be live and exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_value_threats(handle: *mut Rules) {
    let rules = unsafe { &mut *handle };
    if !rules.use_threats {
        for slot in &mut rules.boards {
            if slot.sparse.is_none() {
                slot.value_threats = Some(Box::new(ThreatTable::new(&slot.board)));
            }
        }
        rules.use_threats = true;
    }
}

/// Calculate the training features from mover-relative cells.
///
/// # Safety
/// Both buffers must hold `count` records and must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_sparse_patterns(
    cells: *const [u8; CELL_COUNT],
    output: *mut [[u16; 4]; CELL_COUNT],
    count: u32,
) -> bool {
    if cells.is_null() || output.is_null() {
        return false;
    }
    let count = count as usize;
    let cells = unsafe { slice::from_raw_parts(cells, count) };
    let output = unsafe { slice::from_raw_parts_mut(output, count) };
    for (cells, row) in cells.iter().zip(output) {
        if cells.iter().any(|&cell| cell > 2) {
            return false;
        }
        *row = PolicyPatterns::new(cells).relative_codes();
    }
    true
}

/// # Safety
/// A non-null handle must come from `wuziqi_rules_create` and be released exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_rules_destroy(handle: *mut Rules) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
/// The handle must be live and exclusively borrowed for this call. For nonzero
/// count, both buffers must hold count records and must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_rules_batch(
    handle: *mut Rules,
    requests: *const RulePath,
    results: *mut MaybeUninit<RulePosition>,
    count: u32,
) -> bool {
    if handle.is_null() {
        return false;
    }
    if count == 0 {
        return true;
    }
    let rules = unsafe { &mut *handle };
    let count = count as usize;
    if count > rules.boards.len() || requests.is_null() || results.is_null() {
        return false;
    }
    let requests = unsafe { slice::from_raw_parts(requests, count) };
    let results = unsafe { slice::from_raw_parts_mut(results, count) };
    for (request, result) in requests.iter().zip(results) {
        let position = rules
            .boards
            .get_mut(request.slot as usize)
            .and_then(|slot| set_path(slot, request, &rules.weights, rules.use_threats));
        result.write(position.unwrap_or(RulePosition {
            cells: [0; CELL_COUNT],
            outcome: INVALID_PATH,
            to_move: 0,
            required_block: INVALID_PATH,
            codes: [0; VALUE_WINDOW_COUNT],
            priors: [0.0; CELL_COUNT],
            threats: [0; THREAT_FEATURE_COUNT],
        }));
    }
    true
}

fn set_path(
    slot: &mut Slot,
    request: &RulePath,
    weights: &[f32],
    use_threats: bool,
) -> Option<RulePosition> {
    let path = request.moves.get(..request.len as usize)?;
    slot.play_path(path)?;
    Some(slot.position(weights, use_threats))
}

/// Start one independent root per requested slot. Each evaluation contains the
/// row-major priors followed by WDL probabilities. A null parameter pointer
/// selects the default search parameters.
///
/// # Safety
/// The handle must be live and exclusive. Both input arrays must hold `count` records.
/// A non-null parameter pointer must reference one readable record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_start(
    handle: *mut Rules,
    roots: *const RulePath,
    evaluations: *const Evaluation,
    count: u32,
    parameters: *const SearchParameters,
) -> bool {
    if handle.is_null() || roots.is_null() || evaluations.is_null() || count == 0 {
        return false;
    }
    let rules = unsafe { &mut *handle };
    let parameters = unsafe { parameters.as_ref() }.copied().unwrap_or_default();
    let count = count as usize;
    if count > rules.boards.len() {
        return false;
    }
    let roots = unsafe { slice::from_raw_parts(roots, count) };
    let evaluations = unsafe { slice::from_raw_parts(evaluations, count) };
    rules.trees.clear();
    rules.pending.clear();
    for (request, eval) in roots.iter().zip(evaluations) {
        let slot_index = request.slot as usize;
        let Some(slot) = rules.boards.get_mut(slot_index) else {
            return false;
        };
        let Some(moves) = request.moves.get(..request.len as usize) else {
            return false;
        };
        if rules.trees.iter().any(|tree| tree.slot == slot_index)
            || slot.play_path(moves).is_none()
            || slot.board.outcome().is_some()
        {
            return false;
        }
        slot.value_threats
            .get_or_insert_with(|| Box::new(ThreatTable::new(&slot.board)));
        let candidates = tactical_candidates(slot);
        let mut tree = Tree::new(
            slot_index,
            moves,
            &slot.board.cells(),
            eval,
            candidates.as_deref(),
            parameters,
        );
        tree.prove_vct(&slot.board, slot.value_threats.as_deref().unwrap(), true);
        rules.trees.push(tree);
    }
    true
}

/// Return VCT probes, proofs, solved flag, and root simulations for each tree.
///
/// # Safety
/// The handle and output array of `count` records must be valid and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_mcts_vct_stats(
    handle: *const Rules,
    output: *mut [u32; 4],
    count: u32,
) -> bool {
    if handle.is_null() || output.is_null() {
        return false;
    }
    let rules = unsafe { &*handle };
    if rules.trees.len() != count as usize || !rules.pending.is_empty() {
        return false;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, count as usize) };
    for (tree, row) in rules.trees.iter().zip(output) {
        *row = tree.vct_stats();
    }
    true
}

/// Return the tactical action for each root just initialized by search_start,
/// before the first simulation.
///
/// # Safety
/// The handle must be live and exclusive. Output must hold `count` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_root_tactics(
    handle: *mut Rules,
    output: *mut u8,
    count: u32,
) -> bool {
    if handle.is_null() || output.is_null() {
        return false;
    }
    let rules = unsafe { &mut *handle };
    if count as usize != rules.trees.len() || !rules.pending.is_empty() {
        return false;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, count as usize) };
    for (cell, tree) in output.iter_mut().zip(&rules.trees) {
        let board = &rules.boards[tree.slot].board;
        *cell = root_tactical_move(board).map_or(INVALID_PATH, |square| {
            (square.row() * SIZE + square.col()) as u8
        });
    }
    true
}

/// Run one simulation per root up to its leaf. Terminal leaves are backed up
/// here. Return the count of packed live leaves requiring inference, or -1.
///
/// # Safety
/// The handle must be live and exclusive. Output must hold at least as many
/// records as the current search has roots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_select(
    handle: *mut Rules,
    output: *mut MaybeUninit<RulePosition>,
    capacity: u32,
) -> i32 {
    if handle.is_null() || output.is_null() {
        return -1;
    }
    let rules = unsafe { &mut *handle };
    let count = rules.trees.len();
    if count == 0 || count > capacity as usize || !rules.pending.is_empty() {
        return -1;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, count) };
    for (index, tree) in rules.trees.iter_mut().enumerate() {
        let slot_index = tree.slot;
        let Some(path) = tree.select() else {
            continue;
        };
        let slot = &mut rules.boards[slot_index];
        if slot.play_path(path).is_none() {
            return -1;
        }
        if let Some(outcome) = slot.board.outcome() {
            tree.finish_terminal(outcome, slot.board.to_move());
        } else if !tree.prove_vct(&slot.board, slot.value_threats.as_deref().unwrap(), false) {
            let position = slot.position(&rules.weights, rules.use_threats);
            let pending = Pending {
                tree: index,
                cells: position.cells,
                candidates: tactical_candidates(slot),
            };
            output[rules.pending.len()].write(position);
            rules.pending.push(pending);
        }
    }
    rules.pending.len() as i32
}

/// Expand and back up the live leaves from the most recent select in the same order.
///
/// # Safety
/// The handle must be live and exclusive. Input must hold `count` evaluations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_submit(
    handle: *mut Rules,
    evaluations: *const Evaluation,
    count: u32,
) -> bool {
    if handle.is_null() {
        return false;
    }
    let rules = unsafe { &mut *handle };
    let count = count as usize;
    if count != rules.pending.len() {
        return false;
    }
    if count == 0 {
        return true;
    }
    if evaluations.is_null() {
        return false;
    }
    let evaluations = unsafe { slice::from_raw_parts(evaluations, count) };
    for (leaf, eval) in rules.pending.drain(..).zip(evaluations) {
        rules.trees[leaf.tree].expand(&leaf.cells, eval, leaf.candidates.as_deref());
    }
    true
}

/// Return root visit counts and deterministic choices in root order.
///
/// # Safety
/// The handle must be live and exclusive. Output must hold `count` visit rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_visits(
    handle: *mut Rules,
    output: *mut MaybeUninit<VisitRow>,
    count: u32,
) -> bool {
    if handle.is_null() || output.is_null() {
        return false;
    }
    let rules = unsafe { &mut *handle };
    let count = count as usize;
    if count == 0 || count != rules.trees.len() || !rules.pending.is_empty() {
        return false;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, count) };
    for (tree, row) in rules.trees.iter().zip(output) {
        let Some(visits) = tree.visits() else {
            return false;
        };
        row.write(visits);
    }
    true
}

/// Return confidence-adjusted root weights without changing the visit counts.
///
/// # Safety
/// The handle must be live and exclusive. Output must hold `count` weight rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wuziqi_search_play_weights(
    handle: *mut Rules,
    output: *mut MaybeUninit<PlayWeights>,
    count: u32,
) -> bool {
    if handle.is_null() || output.is_null() {
        return false;
    }
    let rules = unsafe { &*handle };
    if count == 0 || count as usize != rules.trees.len() || !rules.pending.is_empty() {
        return false;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, count as usize) };
    for (tree, row) in rules.trees.iter().zip(output) {
        let Some(weights) = tree.play_weights() else {
            return false;
        };
        row.write(weights);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wuziqi::board::SIZE;

    fn path(slot: u32, moves: &[u8]) -> RulePath {
        let mut request = RulePath {
            slot,
            len: moves.len() as u32,
            moves: [0; CELL_COUNT],
        };
        request.moves[..moves.len()].copy_from_slice(moves);
        request
    }

    fn batch(handle: *mut Rules, requests: &[RulePath]) -> Vec<RulePosition> {
        let mut output = Vec::with_capacity(requests.len());
        assert!(unsafe {
            wuziqi_rules_batch(
                handle,
                requests.as_ptr(),
                output.spare_capacity_mut().as_mut_ptr(),
                requests.len() as u32,
            )
        });
        unsafe { output.set_len(requests.len()) };
        output
    }

    #[test]
    fn verified_vct_selects_a_proven_win_before_any_simulation() {
        let handle = wuziqi_rules_create(1);
        let root = path(0, &[83, 0, 84, 12, 85, 156]);
        let mut evaluation = [0.0; puct::WIDTH];
        evaluation[1] = 1.0;
        let parameters = SearchParameters {
            verified_vct: 1,
            ..SearchParameters::default()
        };
        let mut info = [0; 4];
        let mut result = MaybeUninit::<VisitRow>::uninit();
        unsafe {
            assert!(wuziqi_search_start(
                handle,
                &root,
                &evaluation,
                1,
                &parameters
            ));
            assert!(wuziqi_mcts_vct_stats(handle, &mut info, 1));
            assert!(wuziqi_search_visits(handle, &mut result, 1));
            wuziqi_rules_destroy(handle);
            let result = result.assume_init();
            assert!(result.greedy == 82 || result.greedy == 86);
            assert_eq!(result.counts[result.greedy as usize], 1);
        }
        assert_eq!(info, [1, 1, 1, 0]);
    }

    #[test]
    fn root_tactical_results_follow_search_root_order() {
        let handle = wuziqi_rules_create(3);
        let paths = [
            path(2, &[0, 13, 1, 15, 2, 17, 3]),
            path(0, &[]),
            path(1, &[0, 13, 1, 14, 2, 15, 3, 16]),
        ];
        let evaluations = [[0.0; puct::WIDTH]; 3];
        let mut output = [0; 3];
        unsafe {
            assert!(wuziqi_search_start(
                handle,
                paths.as_ptr(),
                evaluations.as_ptr(),
                3,
                ptr::null(),
            ));
            assert!(wuziqi_search_root_tactics(handle, output.as_mut_ptr(), 3));
            wuziqi_rules_destroy(handle);
        }
        assert_eq!(output, [4, INVALID_PATH, 4]);
    }

    #[test]
    fn sixth_move_search_ignores_a_prior_that_misses_both_defenses() {
        let handle = wuziqi_rules_create(1);
        let root = path(0, &[83, 0, 84, 12, 85]);
        let mut evaluation = [0.0; puct::WIDTH];
        evaluation[1] = 1.0;
        let mut leaf = MaybeUninit::uninit();
        unsafe {
            assert!(wuziqi_search_start(
                handle,
                &root,
                &evaluation,
                1,
                ptr::null()
            ));
            assert_eq!(wuziqi_search_select(handle, &mut leaf, 1), 1);
            let cells = leaf.assume_init().cells;
            wuziqi_rules_destroy(handle);
            assert!(cells[82] == 2 || cells[86] == 2);
            assert_eq!(cells[1], 0);
        }
    }

    #[test]
    fn batch_preserves_slots_and_can_rewind_from_a_terminal_position() {
        let handle = wuziqi_rules_create(2);
        let first = batch(
            handle,
            &[
                path(
                    0,
                    &[
                        0,
                        SIZE as u8,
                        1,
                        SIZE as u8 + 2,
                        2,
                        SIZE as u8 + 4,
                        3,
                        SIZE as u8 + 6,
                        4,
                    ],
                ),
                path(1, &[40]),
            ],
        );
        assert_eq!(first[0].outcome, 1);
        assert_eq!(first[1].cells[40], 1);

        let next = batch(
            handle,
            &[
                path(
                    0,
                    &[
                        0,
                        SIZE as u8,
                        1,
                        SIZE as u8 + 2,
                        2,
                        SIZE as u8 + 4,
                        3,
                        SIZE as u8 + 6,
                        5,
                    ],
                ),
                path(1, &[40, 39, 40]),
            ],
        );
        assert_eq!(next[0].outcome, 0);
        assert_eq!(&next[0].cells[..6], &[1, 1, 1, 1, 0, 1]);
        assert_eq!(next[1].outcome, INVALID_PATH);

        let reset = batch(handle, &[path(0, &[]), path(1, &[40, 38])]);
        assert_eq!(reset[0].cells, [0; CELL_COUNT]);
        assert_eq!(&reset[1].cells[38..41], &[2, 0, 1]);
        unsafe { wuziqi_rules_destroy(handle) };
    }
}
