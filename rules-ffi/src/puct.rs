use std::cmp::Ordering;

use wuziqi::board::{CELL_COUNT, Outcome, Player};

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

struct Edge {
    action: u8,
    prior: f64,
    child: Option<usize>,
    visits: u32,
    outcome_sum: f64,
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
            network_outcome: evaluation[CELL_COUNT] - evaluation[CELL_COUNT + 2],
            unvisited,
            ..Self::default()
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
        for (index, edge) in self.edges.iter().enumerate() {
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

pub(crate) struct Tree {
    pub(crate) slot: usize,
    parameters: SearchParameters,
    root_len: usize,
    path: Vec<u8>,
    nodes: Vec<Node>,
    trail: Vec<(usize, usize)>,
    root_outcome_squares: PlayWeights,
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
        }
    }

    /// Return the full path for an unseen leaf, or finish a cached terminal simulation.
    pub(crate) fn select(&mut self) -> Option<&[u8]> {
        self.path.truncate(self.root_len);
        self.trail.clear();
        let mut index = 0;
        loop {
            let node = &mut self.nodes[index];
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
        let edges = &self.nodes[0].edges;
        let peak = f64::from(edges.iter().map(|edge| edge.visits).max()?);
        let mut weights = [0.0; CELL_COUNT];
        let mut confidence = [(0.0, 0.0); CELL_COUNT];
        let mut best: Option<usize> = None;
        for edge in edges {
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
            for edge in edges {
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

    pub(crate) fn visits(&self) -> Option<VisitRow> {
        let edges = &self.nodes[0].edges;
        let mut counts = [0; CELL_COUNT];
        for edge in edges {
            counts[edge.action as usize] = edge.visits;
        }
        let greedy = edges.iter().max_by(|a, b| {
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
