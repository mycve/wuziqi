from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from math import exp, isfinite, log
from random import Random
from time import perf_counter

import torch

from .policy import PolicyNetwork, policy_planes
from .rules import CELL_COUNT, FORCED_LOSS, NO_LOSS_PROVEN, SIZE, Position, Rules, SearchParameters
from .run_config import Exploration
from .value import ValueNetwork, batch_value_features


def katagomo_temperature(plies: int, early: float, late: float, halflife: float) -> float:
    return late + (early - late) * 0.5 ** (plies * 19 / (halflife * SIZE))


def katagomo_root_prior(
    priors: list[float], stones: bytes, rng: Random, plies: int, exploration: Exploration,
) -> None:
    legal = [move for move, stone in enumerate(stones) if stone == 0]
    temperature = katagomo_temperature(
        plies, exploration.root_temperature, exploration.root_temperature_final,
        exploration.temperature_halflife_19x19,
    )
    peak = max(priors[move] for move in legal)
    weights = [(priors[move] / peak) ** (1.0 / temperature) for move in legal]
    total = sum(weights)
    normalized = [weight / total for weight in weights]
    fraction = exploration.dirichlet_fraction
    if fraction:
        log_policy = [log(min(0.01, probability) + 1e-20) for probability in normalized]
        average = sum(log_policy) / len(legal)
        shaped = [max(0.0, log_probability - average) for log_probability in log_policy]
        shaped_total = sum(shaped)
        uniform = 1.0 / len(legal)
        proportions = [uniform] * len(legal)
        if shaped_total:
            proportions = [0.5 * (uniform + weight / shaped_total) for weight in shaped]
        noise = [rng.gammavariate(weight * exploration.dirichlet_total_concentration, 1.0)
                 for weight in proportions]
        noise_total = sum(noise)
        if noise_total > 0 and isfinite(noise_total):
            normalized = [(1 - fraction) * prior + fraction * sample / noise_total
                          for prior, sample in zip(normalized, noise, strict=True)]
    for move, prior in zip(legal, normalized, strict=True):
        priors[move] = prior


def choose_move(greedy: int, counts: Sequence[int | float], rng: Random, temperature: float) -> int:
    if temperature == 0:
        return greedy
    if temperature == 1:
        return rng.choices(range(CELL_COUNT), weights=counts)[0]
    peak = max(counts)
    weights = [exp(log(count / peak) / temperature) if count else 0 for count in counts]
    return rng.choices(range(CELL_COUNT), weights=weights)[0]


@dataclass(slots=True)
class SearchRoot:
    slot: int
    position: Position
    rng: Random
    moves: list[int] = field(default_factory=list)


def review_candidates(greedy: int, visits: Sequence[int], priors: Sequence[float]) -> tuple[int, ...]:
    ranked = sorted(
        (move for move, count in enumerate(visits) if count > 0 and move != greedy),
        key=lambda move: (-visits[move], move),
    )
    if len(ranked) > 2:
        best_prior = max(ranked[2:], key=lambda move: (priors[move], -move))
        return greedy, *ranked[:2], best_prior
    return greedy, *ranked


def sample_guarded(
    rules: Rules, root: SearchRoot, move: int, visits: tuple[int, ...],
) -> tuple[int, tuple[int, ...]]:
    alternatives = [cell for cell, count in enumerate(visits) if count and cell != move]
    if not alternatives:
        return move, visits
    candidates = [move, *sorted(alternatives, key=lambda cell: -visits[cell])]
    proofs = rules.sampling_proofs(root.moves, candidates, nodes=255)
    if proofs[0] == FORCED_LOSS and NO_LOSS_PROVEN in proofs:
        rejected = {cell for cell, proof in zip(candidates, proofs, strict=True) if proof == FORCED_LOSS}
        corrected = tuple(0 if cell in rejected else count for cell, count in enumerate(visits))
        return candidates[proofs.index(NO_LOSS_PROVEN)], corrected
    return move, visits


class Mcts:
    def __init__(
        self, rules: Rules, policy: PolicyNetwork, value: ValueNetwork,
        exploration: Exploration | None = Exploration(), *,
        deterministic: bool = False,
    ) -> None:
        self.rules = rules
        self.policy = policy
        self.policy_forward = policy
        self.value = value
        self.value_forward = value
        self.exploration = (
            replace(exploration, dirichlet_fraction=0.0)
            if deterministic and exploration is not None else exploration
        )
        self.deterministic = deterministic

    @property
    def alpha_beta_review(self) -> bool:
        return self.exploration is not None and self.exploration.alpha_beta_root_review and not self.deterministic

    def prepare_inference(self) -> None:
        if self.alpha_beta_review:
            snapshot = BytesIO()
            torch.save(self.value.state_dict(), snapshot)
            self.rules.set_alpha_beta_value(snapshot.getvalue())
        self.value_forward = self.value.inference()
        self.policy_forward = self.policy.cpu_inference()

    def _evaluate_live(self, positions: list[Position]) -> torch.Tensor:
        cells = bytearray().join(position.stones for position in positions)
        stones = torch.frombuffer(cells, dtype=torch.uint8).reshape(-1, CELL_COUNT)
        turns = torch.tensor([position.to_move for position in positions])
        logits = self.policy_forward(policy_planes(stones, turns))
        if self.exploration is not None:
            logits = logits / self.exploration.nn_policy_temperature
        priors = logits.masked_fill(stones != 0, -torch.inf).softmax(dim=1)

        codes = [position.value_codes for position in positions]
        if all(code is not None for code in codes):
            features = torch.frombuffer(
                bytearray().join(code for code in codes if code is not None), dtype=torch.int32
            ).reshape(len(positions), -1)
        else:
            features = batch_value_features(stones, turns)
        wdl = self.value_forward(features).softmax(dim=1)
        return torch.cat((priors, wdl), dim=1).to(dtype=torch.float64)

    @torch.inference_mode()
    def search(
        self, games: list[SearchRoot], simulations: int, time_limit: float | None = None
    ) -> list[tuple[int, tuple[int, ...]]]:
        if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
            raise ValueError("MCTS time_limit must be a positive number of seconds")
        deadline = perf_counter() + time_limit if time_limit is not None else None
        if simulations < 1 or any(game.position.outcome != "live" for game in games):
            raise ValueError("MCTS requires a live position and at least one simulation")
        if not games:
            return []
        roots = self._evaluate_live([game.position for game in games])
        explore = self.exploration
        review_priors = roots[:, :CELL_COUNT].tolist() if self.alpha_beta_review else None
        if explore is not None:
            for game, evaluation in zip(games, roots, strict=True):
                priors = evaluation[:CELL_COUNT].tolist()
                katagomo_root_prior(priors, game.position.stones, game.rng, len(game.moves), explore)
                evaluation[:CELL_COUNT] = torch.tensor(priors, dtype=torch.float64)
        parameters = None if explore is None else SearchParameters(
            explore.cpuct, explore.cpuct_log, explore.cpuct_base, explore.cpuct_visit_offset,
            -1.0 if explore.fpu_reduction is None else explore.fpu_reduction,
            -1.0 if explore.root_fpu_reduction is None else explore.root_fpu_reduction,
            explore.mcts_verified_vct,
        )
        self.rules.search_start([(game.slot, game.moves) for game in games], roots, parameters)
        if explore is not None and not self.deterministic:
            tactics = self.rules.search_root_tactics(len(games))

        verified_vct = explore is not None and explore.mcts_verified_vct
        for iteration in range(simulations):
            if deadline is not None and iteration != 0 and perf_counter() >= deadline:
                break
            if verified_vct and all(
                solved for _, _, solved, _ in self.rules.search_vct_stats(len(games))
            ):
                break
            leaves = self.rules.search_select()
            if leaves:
                self.rules.search_submit(self._evaluate_live(leaves))

        visits = self.rules.search_visits(len(games))
        if explore is None or self.deterministic:
            return visits
        decisions = []
        selection = self.rules.search_play_weights(len(games))
        proofs = [row[2] for row in self.rules.search_vct_stats(len(games))] if verified_vct else [0] * len(games)
        replacements = [greedy for greedy, _ in visits]
        if review_priors is not None:
            candidates = [
                (greedy,) if forced is not None or proof else review_candidates(greedy, counts, priors)
                for (greedy, counts), priors, forced, proof in zip(
                    visits, review_priors, tactics, proofs, strict=True,
                )
            ]
            if any(len(row) > 1 for row in candidates):
                replacements = self.rules.search_rerank(candidates)
        for game, (greedy, counts), weights, forced, proof, replacement in zip(
            games, visits, selection, tactics, proofs, replacements, strict=True,
        ):
            if proof == 1:
                decisions.append((greedy, counts))
                continue
            temperature = katagomo_temperature(
                len(game.moves), explore.temperature, explore.temperature_final, explore.temperature_halflife_19x19,
            )
            if replacement != greedy:
                counts, weights = list(counts), list(weights)
                counts[greedy], counts[replacement] = counts[replacement], counts[greedy]
                weights[greedy], weights[replacement] = weights[replacement], weights[greedy]
                counts = tuple(counts)
                greedy = replacement
            move = choose_move(greedy, weights, game.rng, temperature)
            if forced is not None:
                move = forced
                target = [0] * CELL_COUNT
                target[forced] = 1
                counts = tuple(target)
            elif explore.vcf_sampling_guard:
                move, counts = sample_guarded(self.rules, game, move, counts)
            decisions.append((move, counts))
        return decisions
