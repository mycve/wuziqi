use std::cmp::Ordering;
use std::time::Duration;

use wuziqi::board::{Board, CELL_COUNT, Outcome, Player, SIZE, Square};
use wuziqi::search::{review_vct, threats::ThreatTable};

const VCT_PROBES_PER_ROOT: u32 = 12;
const VCT_ROOT_NODES: u32 = 1536;
const VCT_LEAF_NODES: u32 = 384;
const VCT_PHASE_TIME: Duration = Duration::from_millis(2);
const LEAF_VCF_STEPS: u8 = 24;
const LEAF_VCF_FOURS: u8 = 3;
const ROOT_VERIFY_AT: u32 = 224;
const ROOT_VERIFY_NODES: u32 = 12_000;
const ROOT_VERIFY_TIME: Duration = Duration::from_millis(8);
const ROOT_VERIFY_MAX: usize = 3;

pub(crate) const WIDTH: usize = CELL_COUNT + 3;
pub type Evaluation = [f64; WIDTH];
pub type PlayWeights = [f64; CELL_COUNT];
type Rank = (i32, i32, f64, f64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SearchParameters {
    pub(crate) cpuct: f64,
    pub(crate) cpuct_log: f64,
    pub(crate) cpuct_base: f64,
    pub(crate) cpuct_visit_offset: f64,
    pub(crate) fpu_reduction: f64,
    pub(crate) root_fpu_reduction: f64,
    pub(crate) verified_vct: u8,
}

impl Default for SearchParameters {
    fn default() -> Self {
        Self {
            cpuct: 1.5,
            cpuct_log: 0.0,
            cpuct_base: 500.0,
            cpuct_visit_offset: 0.0,
            fpu_reduction: -1.0,
            root_fpu_reduction: -1.0,
            verified_vct: 0,
        }
    }
}

impl SearchParameters {
    fn tracks_fpu(self) -> bool {
        self.fpu_reduction >= 0.0 || self.root_fpu_reduction >= 0.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Estimate {
    win: f64,
    draw: f64,
    loss: f64,
    terminal_plies: Option<u8>,
}

impl Estimate {
    fn from_evaluation(evaluation: &Evaluation) -> Self {
        Self {
            win: evaluation[CELL_COUNT],
            draw: evaluation[CELL_COUNT + 1],
            loss: evaluation[CELL_COUNT + 2],
            terminal_plies: None,
        }
    }

    fn terminal(outcome: Outcome, to_move: Player) -> Self {
        let terminal = Self {
            terminal_plies: Some(0),
            ..Self::default()
        };
        match outcome {
            Outcome::Win(winner) if winner == to_move => Self {
                win: 1.0,
                ..terminal
            },
            Outcome::Win(_) => Self {
                loss: 1.0,
                ..terminal
            },
            Outcome::Draw => Self {
                draw: 1.0,
                ..terminal
            },
        }
    }

    fn for_parent(self) -> Self {
        Self {
            win: self.loss,
            draw: self.draw,
            loss: self.win,
            terminal_plies: self.terminal_plies.map(|plies| plies + 1),
        }
    }
}

fn bucket(score: f64) -> i32 {
    (50.0 * score).round_ties_even() as i32
}

#[derive(Clone, Copy)]
enum Solution {
    Win { action: u8, plies: u8 },
    Loss { plies: u8 },
}

impl Solution {
    fn estimate(self) -> Estimate {
        match self {
            Self::Win { plies, .. } => Estimate {
                win: 1.0,
                terminal_plies: Some(plies),
                ..Estimate::default()
            },
            Self::Loss { plies } => Estimate {
                loss: 1.0,
                terminal_plies: Some(plies),
                ..Estimate::default()
            },
        }
    }

    fn for_parent(self, action: u8) -> Self {
        match self {
            Self::Win { plies, .. } => Self::Loss { plies: plies + 1 },
            Self::Loss { plies } => Self::Win {
                action,
                plies: plies + 1,
            },
        }
    }
}

struct Edge {
    action: u8,
    prior: f64,
    child: Option<usize>,
    visits: u32,
    outcome_sum: f64,
    proof: Option<Solution>,
    terminal_speed_sum: f64,
    outcome: f64,
    outcome_bin: i32,
    speed: f64,
}

impl Edge {
    fn new(action: u8, prior: f64) -> Self {
        Self {
            action,
            prior,
            child: None,
            visits: 0,
            outcome_sum: 0.0,
            proof: None,
            terminal_speed_sum: 0.0,
            outcome: 0.0,
            outcome_bin: 0,
            speed: 0.0,
        }
    }

    fn record(&mut self, estimate: Estimate) {
        self.visits += 1;
        let outcome = estimate.win - estimate.loss;
        self.outcome_sum += outcome;
        if let Some(plies) = estimate.terminal_plies {
            self.terminal_speed_sum += outcome * (1.0 - f64::from(plies) / CELL_COUNT as f64);
        }
        let visits = f64::from(self.visits);
        self.outcome = self.outcome_sum / visits;
        self.outcome_bin = bucket(self.outcome);
        self.speed = self.terminal_speed_sum / visits;
    }

    fn refuted(&self) -> bool {
        matches!(self.proof, Some(Solution::Loss { .. }))
    }

    fn rank(&self, exploration: f64) -> Rank {
        let bonus = exploration * self.prior / f64::from(1 + self.visits);
        (
            bucket(self.outcome + bonus),
            self.outcome_bin,
            self.speed,
            bonus,
        )
    }
}

#[derive(Default)]
struct Node {
    terminal: Option<Estimate>,
    solution: Option<Solution>,
    all_legal_moves: bool,
    network_outcome: f64,
    child_outcome_sum: f64,
    visited_policy_mass: f64,
    unvisited: Vec<(u8, f64)>,
    edges: Vec<Edge>,
    visits: u32,
}

impl Node {
    fn live(cells: &[u8; CELL_COUNT], evaluation: &Evaluation, candidates: Option<&[u8]>) -> Self {
        let mut unvisited: Vec<_> = cells
            .iter()
            .zip(evaluation)
            .enumerate()
            .filter_map(|(action, (&cell, &prior))| {
                let action = action as u8;
                (cell == 0 && candidates.is_none_or(|legal| legal.contains(&action)))
                    .then_some((action, prior))
            })
            .collect();
        if candidates.is_some() {
            let sum: f64 = unvisited.iter().map(|(_, weight)| *weight).sum();
            let uniform = 1.0 / unvisited.len() as f64;
            for (_, weight) in &mut unvisited {
                *weight = if sum > 0.0 { *weight / sum } else { uniform };
            }
        }
        Self {
            all_legal_moves: unvisited.len() == cells.iter().filter(|&&cell| cell == 0).count(),
            network_outcome: evaluation[CELL_COUNT] - evaluation[CELL_COUNT + 2],
            unvisited,
            ..Self::default()
        }
    }

    fn has_alternative(&self) -> bool {
        !self.unvisited.is_empty() || self.edges.iter().any(|edge| !edge.refuted())
    }

    fn record_proof(&mut self, selected: usize, child: Solution) {
        let edge = &mut self.edges[selected];
        let proof = child.for_parent(edge.action);
        edge.proof = Some(proof);
        if matches!(proof, Solution::Win { .. }) {
            self.solution = Some(proof);
        } else if self.all_legal_moves
            && self.unvisited.is_empty()
            && self.edges.iter().all(Edge::refuted)
        {
            let plies = self
                .edges
                .iter()
                .filter_map(|edge| match edge.proof {
                    Some(Solution::Loss { plies }) => Some(plies),
                    _ => None,
                })
                .max()
                .expect("proved loss has at least one evaluated move");
            self.solution = Some(Solution::Loss { plies });
        }
    }

    fn choose_edge(&mut self, parameters: SearchParameters, root: bool) -> usize {
        if self.visits == 0 {
            // Pop the largest prior first, using row-major order to break equal priors.
            self.unvisited.sort_unstable_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(Ordering::Equal)
                    .then(b.0.cmp(&a.0))
            });
        }
        let visits = f64::from(self.visits);
        let mut cpuct = parameters.cpuct;
        if parameters.cpuct_log != 0.0 {
            cpuct += parameters.cpuct_log * (visits / parameters.cpuct_base).ln_1p();
        }
        let visits_for_exploration = if parameters.cpuct_visit_offset == 0.0 {
            visits.max(1.0)
        } else {
            visits + parameters.cpuct_visit_offset
        };
        let exploration = cpuct * visits_for_exploration.sqrt();
        let reduction = if root {
            parameters.root_fpu_reduction
        } else {
            parameters.fpu_reduction
        };
        let unvisited_outcome = if reduction >= 0.0 {
            let parent = (self.network_outcome + self.child_outcome_sum) / (1.0 + visits);
            parent - reduction * self.visited_policy_mass.sqrt()
        } else {
            self.network_outcome.min(0.0)
        };
        self.visits += 1;
        let mut best_index = None;
        let mut best = self.unvisited.last().map(|&(action, prior)| {
            let bonus = exploration * prior;
            (
                (
                    bucket(unvisited_outcome + bonus),
                    bucket(unvisited_outcome),
                    0.0,
                    bonus,
                ),
                action,
            )
        });
        let skip_refuted = parameters.verified_vct != 0 && self.has_alternative();
        for (index, edge) in self.edges.iter().enumerate() {
            if skip_refuted && edge.refuted() {
                continue;
            }
            let rank = edge.rank(exploration);
            if best.is_none_or(|(best_rank, action)| {
                rank > best_rank || (rank == best_rank && edge.action < action)
            }) {
                best = Some((rank, edge.action));
                best_index = Some(index);
            }
        }
        if let Some(index) = best_index {
            return index;
        }
        let (action, prior) = self.unvisited.pop().expect("live node has a legal edge");
        if reduction >= 0.0 {
            self.visited_policy_mass += prior;
        }
        let index = self.edges.len();
        self.edges.push(Edge::new(action, prior));
        index
    }
}

#[repr(C)]
pub struct VisitRow {
    pub(crate) counts: [u32; CELL_COUNT],
    pub(crate) greedy: u32,
}

/// 根走方视角，和棋半分。两个候选 Q 相等表示不提供训练对。
#[repr(C)]
#[derive(Default)]
pub struct RootTarget {
    score: f64,
    better_q: f64,
    worse_q: f64,
    better: u32,
    worse: u32,
}

pub(crate) struct Tree {
    pub(crate) slot: usize,
    parameters: SearchParameters,
    root_len: usize,
    path: Vec<u8>,
    nodes: Vec<Node>,
    trail: Vec<(usize, usize)>,
    root_outcome_squares: PlayWeights,
    vct_probes: u32,
    vct_proofs: u32,
}

impl Tree {
    pub(crate) fn new(
        slot: usize,
        moves: &[u8],
        cells: &[u8; CELL_COUNT],
        evaluation: &Evaluation,
        candidates: Option<&[u8]>,
        parameters: SearchParameters,
    ) -> Self {
        let mut path = Vec::with_capacity(CELL_COUNT);
        path.extend_from_slice(moves);
        Self {
            slot,
            parameters,
            root_len: moves.len(),
            path,
            nodes: vec![Node::live(cells, evaluation, candidates)],
            trail: Vec::new(),
            root_outcome_squares: [0.0; CELL_COUNT],
            vct_probes: 0,
            vct_proofs: 0,
        }
    }

    pub(crate) fn prove_vct(
        &mut self,
        board: &Board,
        threats: &mut ThreatTable,
        root: bool,
    ) -> bool {
        let player = board.to_move();
        if self.parameters.verified_vct == 0 || !threats.has_forcing_attack(player) {
            return false;
        }
        // A forced block has only one reply. Check these narrow lines even
        // after the shared budget for full defensive verification is spent.
        let vcf = if root {
            None
        } else {
            let mut steps = 0..LEAF_VCF_STEPS;
            threats.continuous_four_win(player, LEAF_VCF_FOURS, &mut || steps.next().is_some())
        };
        let (first, plies) = if let Some(win) = vcf {
            win
        } else {
            if self.vct_probes >= VCT_PROBES_PER_ROOT {
                return false;
            }
            self.vct_probes += 1;
            let nodes = if root { VCT_ROOT_NODES } else { VCT_LEAF_NODES };
            let report = review_vct(board, nodes, VCT_PHASE_TIME);
            let (Some(win), Some(plies)) = (report.candidate, report.verified_plies) else {
                return false;
            };
            self.vct_proofs += 1;
            (win.first, plies)
        };
        let action = (first.row() * SIZE + first.col()) as u8;
        let solution = Solution::Win { action, plies };
        if root {
            self.nodes[0].solution = Some(solution);
        } else {
            self.finish_leaf(
                Node {
                    solution: Some(solution),
                    ..Node::default()
                },
                solution.estimate(),
            );
        }
        true
    }

    pub(crate) fn vct_stats(&self) -> [u32; 4] {
        let root = &self.nodes[0];
        let solved = match root.solution {
            None => 0,
            Some(Solution::Win { .. }) => 1,
            Some(Solution::Loss { .. }) => 2,
        };
        [self.vct_probes, self.vct_proofs, solved, root.visits]
    }

    /// Recheck the leading root moves after the tree has settled. The ordinary
    /// leaf probe is intentionally small and may have skipped this child.
    fn verify_leading_root_actions(&mut self, phase_time: Duration) {
        let root = &mut self.nodes[0];
        if self.parameters.verified_vct == 0
            || root.visits != ROOT_VERIFY_AT
            || root.solution.is_some()
            || root.edges.len() < 2
        {
            return;
        }
        let mut candidates: Vec<_> = root
            .edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| !edge.refuted())
            .map(|(i, edge)| (i, edge.action, edge.visits))
            .collect();
        candidates.sort_unstable_by_key(|&(_, action, visits)| (std::cmp::Reverse(visits), action));
        let mut board = Board::default();
        board
            .play_path(&self.path[..self.root_len])
            .expect("legal root path");
        for (index, action, _) in candidates.into_iter().take(ROOT_VERIFY_MAX) {
            let mut child = board.clone();
            let square = Square::new(action as usize / SIZE, action as usize % SIZE)
                .expect("root edge is on the board");
            child.play(square).expect("legal root move");
            if child.outcome().is_some() {
                break;
            }
            let proof = review_vct(&child, ROOT_VERIFY_NODES, phase_time);
            let (Some(win), Some(plies)) = (proof.candidate, proof.verified_plies) else {
                break;
            };
            root.record_proof(
                index,
                Solution::Win {
                    action: (win.first.row() * SIZE + win.first.col()) as u8,
                    plies,
                },
            );
        }
    }

    /// Return the full path for an unseen leaf, or finish a cached terminal simulation.
    pub(crate) fn select(&mut self) -> Option<&[u8]> {
        self.verify_leading_root_actions(ROOT_VERIFY_TIME);
        self.path.truncate(self.root_len);
        self.trail.clear();
        let mut index = 0;
        loop {
            let node = &mut self.nodes[index];
            if let Some(solution) = node.solution {
                self.backup(solution.estimate());
                return None;
            }
            if let Some(terminal) = node.terminal {
                self.backup(terminal);
                return None;
            }
            let selected = node.choose_edge(self.parameters, index == 0);
            let edge = &node.edges[selected];
            self.trail.push((index, selected));
            self.path.push(edge.action);
            match edge.child {
                Some(child) => index = child,
                None => return Some(&self.path),
            }
        }
    }

    pub(crate) fn expand(
        &mut self,
        cells: &[u8; CELL_COUNT],
        evaluation: &Evaluation,
        candidates: Option<&[u8]>,
    ) {
        self.finish_leaf(
            Node::live(cells, evaluation, candidates),
            Estimate::from_evaluation(evaluation),
        );
    }

    pub(crate) fn finish_terminal(&mut self, outcome: Outcome, to_move: Player) {
        let estimate = Estimate::terminal(outcome, to_move);
        self.finish_leaf(
            Node {
                terminal: Some(estimate),
                ..Node::default()
            },
            estimate,
        );
    }

    fn finish_leaf(&mut self, node: Node, estimate: Estimate) {
        let (parent, selected) = *self.trail.last().expect("leaf selected");
        self.nodes[parent].edges[selected].child = Some(self.nodes.len());
        self.nodes.push(node);
        self.backup(estimate);
    }

    fn backup(&mut self, mut estimate: Estimate) {
        for &(node, selected) in self.trail.iter().rev() {
            estimate = estimate.for_parent();
            let child = self.nodes[node].edges[selected].child;
            if let Some(proof) = child.and_then(|i| self.nodes[i].solution) {
                self.nodes[node].record_proof(selected, proof);
            }
            let parent = &mut self.nodes[node];
            if self.parameters.tracks_fpu() {
                parent.child_outcome_sum += estimate.win - estimate.loss;
            }
            let edge = &mut parent.edges[selected];
            edge.record(estimate);
            if node == 0 {
                let outcome = estimate.win - estimate.loss;
                self.root_outcome_squares[edge.action as usize] += outcome * outcome;
            }
        }
    }

    pub(crate) fn play_weights(&self) -> Option<PlayWeights> {
        let root = &self.nodes[0];
        let filter = root.edges.iter().any(Edge::refuted) && root.has_alternative();
        let active = || root.edges.iter().filter(|edge| !filter || !edge.refuted());
        if matches!(root.solution, Some(Solution::Win { .. })) {
            return self.visits().map(|row| row.counts.map(f64::from));
        }
        let Some(peak) = active().map(|edge| edge.visits).max().map(f64::from) else {
            return self.visits().map(|row| row.counts.map(f64::from));
        };
        let mut weights = [0.0; CELL_COUNT];
        let mut confidence = [(0.0, 0.0); CELL_COUNT];
        let mut best: Option<usize> = None;
        for edge in active() {
            let action = edge.action as usize;
            let count = f64::from(edge.visits);
            if count == 0.0 {
                continue;
            }
            weights[action] = count;
            let mean_squared = edge.outcome * edge.outcome;
            let second_moment =
                (self.root_outcome_squares[action] / count).max(mean_squared + 1e-8);
            // One unweighted sample per visit in this tree. The small variance
            // prior avoids treating an underexplored move as certain.
            let prior = 1.0 / (count * count);
            let variance = (count * second_moment + prior) / (count + prior) - mean_squared;
            let radius = 5.0 * (variance.max(0.0) / count).sqrt();
            confidence[action] = (edge.outcome - radius, radius);
            if count >= 0.15 * peak
                && best.is_none_or(|old| confidence[action].0 > confidence[old].0)
            {
                best = Some(action);
            }
        }
        if let Some(best) = best {
            for edge in active() {
                let action = edge.action as usize;
                if action == best {
                    continue;
                }
                let (lcb, radius) = confidence[action];
                let gap = confidence[best].0 - lcb;
                if gap > 0.0 {
                    let factor = (radius + gap) / (radius + 0.2 * gap);
                    weights[best] = weights[best].max(factor * factor * weights[action]);
                }
            }
        }
        let threshold = (weights.iter().copied().fold(0.0, f64::max) / 64.0).min(1.0);
        for weight in &mut weights {
            if *weight < threshold {
                *weight = 0.0;
            }
        }
        Some(weights)
    }

    pub(crate) fn target(&self) -> Option<RootTarget> {
        let root = &self.nodes[0];
        if let Some(proof) = root.solution {
            return Some(RootTarget {
                score: proof.estimate().win,
                ..RootTarget::default()
            });
        }
        if root.visits == 0 {
            return None;
        }
        // Edge.record 已翻到父方。已证败着的历史访问按零分计入。
        let q = |edge: &Edge| (0.5 + 0.5 * edge.outcome).clamp(0.0, 1.0);
        let total: f64 = root
            .edges
            .iter()
            .filter(|edge| !edge.refuted())
            .map(|edge| f64::from(edge.visits) * q(edge))
            .sum();
        let mut target = RootTarget {
            score: (total / f64::from(root.visits)).clamp(0.0, 1.0),
            ..RootTarget::default()
        };
        // 有多种防法时保留防守与反击的比较，唯一强制着自然凑不成对。
        // 先按访问量选两着，避免按 Q 极值挑出偶然的高低分。
        let eligible = root.edges.iter().filter(|edge| {
            edge.visits >= 8.max(root.visits.div_ceil(32))
                && edge.proof.is_none()
                && !edge.child.is_some_and(|i| self.nodes[i].terminal.is_some())
        });
        let Some(a) = eligible.clone().max_by_key(|edge| edge.visits) else {
            return Some(target);
        };
        let Some(b) = eligible
            .filter(|edge| edge.action != a.action)
            .max_by_key(|edge| edge.visits)
        else {
            return Some(target);
        };
        let (better, worse) = if q(a) > q(b) { (a, b) } else { (b, a) };
        // 以两倍标准误作噪声过滤。原统计量是胜减负，尺度为得分率的两倍。
        let noise = |edge: &Edge| {
            let n = f64::from(edge.visits);
            let m2 = self.root_outcome_squares[edge.action as usize] / n;
            (m2 - edge.outcome.powi(2)).max(0.0) / (n - 1.0)
        };
        let gap = q(better) - q(worse);
        if gap >= 0.10 && gap * gap >= noise(a) + noise(b) {
            target.better = u32::from(better.action);
            target.worse = u32::from(worse.action);
            target.better_q = q(better);
            target.worse_q = q(worse);
        }
        Some(target)
    }

    pub(crate) fn visits(&self) -> Option<VisitRow> {
        let root = &self.nodes[0];
        let edges = &root.edges;
        let mut counts = [0; CELL_COUNT];
        if let Some(Solution::Win { action, .. }) = root.solution {
            counts[action as usize] = 1;
            return Some(VisitRow {
                counts,
                greedy: u32::from(action),
            });
        }
        let filter = edges.iter().any(Edge::refuted) && root.has_alternative();
        for edge in edges.iter().filter(|edge| !filter || !edge.refuted()) {
            counts[edge.action as usize] = edge.visits;
        }
        if filter && counts.iter().all(|&count| count == 0) {
            let &(action, _) = root.unvisited.last()?;
            counts[action as usize] = 1;
            return Some(VisitRow {
                counts,
                greedy: u32::from(action),
            });
        }
        let greedy = edges
            .iter()
            .filter(|edge| !filter || !edge.refuted())
            .max_by(|a, b| {
                (a.visits, a.rank(0.0), -(a.action as i16))
                    .partial_cmp(&(b.visits, b.rank(0.0), -(b.action as i16)))
                    .unwrap_or(Ordering::Equal)
            })?;
        Some(VisitRow {
            counts,
            greedy: greedy.action as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_target_uses_parent_scores_and_filters_uncertain_pairs() {
        let mut tree = Tree::new(
            0,
            &[],
            &[0; CELL_COUNT],
            &[0.0; WIDTH],
            None,
            SearchParameters::default(),
        );
        for (action, visits, outcome) in [(3, 16, 0.0), (4, 8, 0.5)] {
            let mut edge = Edge::new(action, 0.5);
            edge.visits = visits;
            edge.outcome = outcome;
            tree.nodes[0].visits += visits;
            tree.nodes[0].edges.push(edge);
            tree.root_outcome_squares[action as usize] = f64::from(visits) * outcome * outcome;
        }
        let target = tree.target().unwrap();
        assert_eq!(target.score, 14.0 / 24.0);
        assert_eq!((target.better, target.worse), (4, 3));
        assert_eq!((target.better_q, target.worse_q), (0.75, 0.5));

        tree.root_outcome_squares[4] = 8.0;
        assert_eq!(tree.target().unwrap().better_q, 0.0);
        tree.root_outcome_squares[4] = 2.0;
        tree.nodes[0].all_legal_moves = false;
        assert_eq!(tree.target().unwrap().better_q, 0.75);
        tree.nodes[0].edges[1].visits = 7;
        assert_eq!(tree.target().unwrap().better_q, 0.0);
        tree.nodes[0].solution = Some(Solution::Loss { plies: 2 });
        assert_eq!(tree.target().unwrap().score, 0.0);
        tree.nodes[0].solution = Some(Solution::Win {
            action: 4,
            plies: 3,
        });
        assert_eq!(tree.target().unwrap().score, 1.0);
    }

    #[test]
    fn continuous_four_refutes_a_move_after_the_vct_quota_is_spent() {
        // The losing branch from self-play game round-250-657.
        let moves = [
            70, 56, 83, 57, 58, 82, 71, 69, 95, 107, 59, 47, 45, 84, 73, 31, 109, 32,
        ];
        let mut board = Board::default();
        board.play_path(&moves).unwrap();
        let mut evaluation = [0.0; WIDTH];
        evaluation[123] = 1.0;
        let mut tree = Tree::new(
            0,
            &moves,
            &board.cells(),
            &evaluation,
            None,
            SearchParameters {
                verified_vct: 1,
                ..SearchParameters::default()
            },
        );
        tree.vct_probes = VCT_PROBES_PER_ROOT;
        let path = tree.select().unwrap();
        assert_eq!(path.last(), Some(&123));
        board.play_path(path).unwrap();
        let mut threats = ThreatTable::new(&board);
        assert!(tree.prove_vct(&board, &mut threats, false));
        assert_eq!(tree.vct_probes, VCT_PROBES_PER_ROOT);
        let losing = &tree.nodes[0].edges[0];
        assert!(losing.refuted());
        assert_eq!(losing.outcome, -1.0);
        assert_eq!(tree.visits().unwrap().counts[123], 0);
    }

    #[test]
    fn root_recheck_excludes_a_certified_losing_move_after_224_simulations() {
        let moves = [
            113, 139, 99, 85, 112, 111, 125, 86, 124, 100, 84, 126, 58, 114, 138, 151, 72, 127,
            115, 101, 88, 110, 70, 98, 74,
        ];
        let mut board = Board::default();
        board.play_path(&moves).unwrap();
        let (losing, alternative) = (109, 71);
        let parameters = SearchParameters {
            verified_vct: 1,
            ..SearchParameters::default()
        };
        let mut tree = Tree::new(
            0,
            &moves,
            &board.cells(),
            &[0.0; WIDTH],
            Some(&[losing, alternative]),
            parameters,
        );
        let root = &mut tree.nodes[0];
        root.unvisited.clear();
        root.edges.push(Edge::new(losing, 0.8));
        root.edges[0].visits = 200;
        root.edges.push(Edge::new(alternative, 0.2));
        root.edges[1].visits = 24;
        root.visits = 223;
        tree.verify_leading_root_actions(Duration::from_secs(1));
        assert_eq!(tree.visits().unwrap().greedy, u32::from(losing));

        tree.nodes[0].visits = 224;
        tree.verify_leading_root_actions(Duration::from_secs(1));
        assert_eq!(tree.select().unwrap().last(), Some(&alternative));
        let report = tree.visits().unwrap();
        assert_eq!(report.counts[losing as usize], 0);
        assert_eq!(report.greedy, u32::from(alternative));
    }

    #[test]
    fn vct_refuted_edges_are_skipped_and_partial_move_sets_cannot_prove_loss() {
        let mut cells = [1; CELL_COUNT];
        cells[..2].fill(0);
        let mut evaluation = [0.0; WIDTH];
        evaluation[0] = 0.9;
        evaluation[1] = 0.1;
        let params = SearchParameters {
            verified_vct: 1,
            ..SearchParameters::default()
        };
        let opponent_win = Solution::Win {
            action: 4,
            plies: 3,
        };

        let mut node = Node::live(&cells, &evaluation, None);
        let first = node.choose_edge(params, true);
        assert_eq!(node.edges[first].action, 0);
        node.record_proof(first, opponent_win);
        assert!(node.solution.is_none());
        let second = node.choose_edge(params, true);
        assert_eq!(node.edges[second].action, 1);
        node.record_proof(second, opponent_win);
        assert!(matches!(node.solution, Some(Solution::Loss { plies: 4 })));

        let mut pruned = Node::live(&cells, &evaluation, Some(&[0]));
        let only = pruned.choose_edge(params, true);
        pruned.record_proof(only, opponent_win);
        assert!(pruned.solution.is_none());
    }

    #[test]
    fn losing_node_revisits_a_better_move_before_trying_another() {
        let mut cells = [1; CELL_COUNT];
        cells[..2].fill(0);
        let mut evaluation = [0.0; WIDTH];
        evaluation[..2].copy_from_slice(&[0.6, 0.4]);
        evaluation[CELL_COUNT + 2] = 1.0;
        let mut node = Node::live(&cells, &evaluation, None);

        let first = node.choose_edge(SearchParameters::default(), false);
        assert_eq!(node.edges[first].action, 0);
        node.edges[first].record(Estimate {
            win: 0.4,
            loss: 0.6,
            ..Estimate::default()
        });
        assert_eq!(node.choose_edge(SearchParameters::default(), false), first);
        assert_eq!(node.edges.len(), 1);
    }

    #[test]
    fn katagomo_fpu_explores_more_at_a_noisy_root() {
        let mut cells = [1; CELL_COUNT];
        cells[..2].fill(0);
        let mut evaluation = [0.0; WIDTH];
        evaluation[..2].copy_from_slice(&[0.6, 0.4]);
        evaluation[CELL_COUNT] = 0.35;
        let parameters = SearchParameters {
            cpuct: 1.0,
            cpuct_log: 0.45,
            cpuct_visit_offset: 0.01,
            fpu_reduction: 0.2,
            root_fpu_reduction: 0.0,
            ..SearchParameters::default()
        };
        for (root, expected_action) in [(true, 1), (false, 0)] {
            let mut node = Node::live(&cells, &evaluation, None);
            let first = node.choose_edge(parameters, root);
            let estimate = Estimate::from_evaluation(&evaluation);
            node.edges[first].record(estimate);
            node.child_outcome_sum = estimate.win - estimate.loss;
            let next = node.choose_edge(parameters, root);
            assert_eq!(node.edges[next].action, expected_action);
        }
    }

    #[test]
    fn confidence_changes_play_weights_without_changing_visits() {
        let mut tree = Tree::new(
            0,
            &[],
            &[0; CELL_COUNT],
            &[0.0; WIDTH],
            None,
            SearchParameters::default(),
        );
        for (index, count, win) in [(0, 40, true), (1, 200, false)] {
            tree.nodes[0].edges.push(Edge::new(index, 0.5));
            tree.trail = vec![(0, index as usize)];
            let leaf = Estimate {
                win: if win { 0.0 } else { 1.0 },
                loss: if win { 1.0 } else { 0.0 },
                ..Estimate::default()
            };
            for _ in 0..count {
                tree.backup(leaf);
            }
        }
        let weights = tree.play_weights().unwrap();
        assert!(weights[0] > weights[1]);
        assert_eq!(weights[1], 200.0);
        assert_eq!(weights[2], 0.0);
        let visits = tree.visits().unwrap();
        assert_eq!(visits.greedy, 1);
        assert_eq!(visits.counts[..2], [40, 200]);
    }

    #[test]
    fn backup_swaps_perspective_and_counts_only_terminal_plies() {
        let leaf = Estimate {
            win: 0.25,
            draw: 0.25,
            loss: 0.5,
            terminal_plies: None,
        };
        let parent = leaf.for_parent();
        assert_eq!(parent.win, 0.5);
        assert_eq!(parent.loss, 0.25);
        assert_eq!(parent.terminal_plies, None);
        let terminal = Estimate::terminal(Outcome::Win(Player::Black), Player::White);
        let parent = terminal.for_parent();
        assert_eq!(
            (parent.win, parent.loss, parent.terminal_plies),
            (1.0, 0.0, Some(1))
        );
        let grandparent = parent.for_parent();
        assert_eq!(
            (
                grandparent.win,
                grandparent.loss,
                grandparent.terminal_plies
            ),
            (0.0, 1.0, Some(2))
        );
    }

    #[test]
    fn puct_ranks_outcome_before_speed_and_prefers_fast_wins_and_slow_losses() {
        let mut fast = Edge::new(0, 0.25);
        let mut slow = Edge::new(1, 0.25);
        fast.record(Estimate {
            win: 1.0,
            terminal_plies: Some(1),
            ..Estimate::default()
        });
        fast.record(Estimate {
            win: 0.2,
            loss: 0.8,
            ..Estimate::default()
        });
        slow.record(Estimate {
            win: 0.62,
            loss: 0.38,
            ..Estimate::default()
        });
        assert!(fast.speed > slow.speed);
        assert_eq!(slow.speed, 0.0);
        assert!(slow.rank(0.0) > fast.rank(0.04));
        let win = |distance| {
            let mut edge = Edge::new(0, 0.25);
            edge.record(Estimate {
                win: 1.0,
                terminal_plies: Some(distance),
                ..Estimate::default()
            });
            edge.rank(0.0)
        };
        let loss = |distance| {
            let mut edge = Edge::new(0, 0.25);
            edge.record(Estimate {
                loss: 1.0,
                terminal_plies: Some(distance),
                ..Estimate::default()
            });
            edge.rank(0.0)
        };
        assert!(win(3) > win(7));
        assert!(loss(8) > loss(2));
    }
}
