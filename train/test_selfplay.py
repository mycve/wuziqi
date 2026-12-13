from hashlib import sha256
import json
from pathlib import Path
from multiprocessing import get_context
from queue import Queue
from random import Random
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import torch

from .evaluate import SIMULATIONS, fixtures_for, opening_pairs, paired_score_interval, play_matches, summarize
from .mcts import Mcts, SearchRoot, choose_move, katagomo_root_prior, katagomo_temperature
from .policy import PolicyNetwork, policy_from_weights, policy_planes
from .replay import Replay, Sample, game_samples
from .rules import (
    CELL_COUNT, EVALUATION_WIDTH, LOSS, SIZE, SYMMETRIES, WIN, Position, RootTarget, Rules, rules_library,
)
from .run_config import EarlyStopConfig, Exploration, RunConfig
from .selfplay import TrainingPlateau, main as train_main, select_openings
from .selfplay_games import ActiveGame, Game, PublishedWeights, collect_games, game_json
from .selfplay_pipeline import SelfplayPipeline, output_lock
from .value import (
    ValueNetwork,
    batch_value_features, clipped_value_activation, value_features, value_from_weights,
)


class MctsTests(unittest.TestCase):
    def test_td_uses_next_root_from_opposite_side_and_survives_replay(self) -> None:
        root = SearchRoot(0, Position(bytes(CELL_COUNT), 2, "black"), Random(1), [0, 1, 2])
        active = ActiveGame(root)
        targets = [RootTarget(0.125), RootTarget(0.375, (1, 2, 0.75, 0.5)), RootTarget(0.75)]
        stones = bytearray(CELL_COUNT)
        visits = (0, 16, 8) + (0,) * (CELL_COUNT - 3)
        for ply, target in enumerate(targets):
            turn = 1 + ply % 2
            active.records.append((bytes(stones), turn, visits, target))
            stones[ply] = turn
        game = active.finish()
        self.assertEqual([s.wdl for s in game.samples], [WIN, LOSS, WIN])
        self.assertEqual([s.td for s in game.samples], [0.859375, 0.0625, 1.0])
        self.assertEqual(game.samples[1].pair, (1, 2, 0.25))
        record = json.loads(game_json(game))
        self.assertEqual(record["samples"][1]["pair_q"], [0.75, 0.5])
        self.assertEqual([s["root_q"] for s in record["samples"]], [0.125, 0.375, 0.75])
        replay = Replay(3)
        replay.extend(game_samples(record))
        rng = Mock(spec=Random)
        rng.randrange.side_effect = [0, 1, 2]
        self.assertEqual([replay.sample(rng) for _ in range(3)], game.samples)
        legacy = {k: record["samples"][1][k] for k in ("stones", "to_move", "visits", "wdl")}
        sample, = game_samples({"samples": [legacy]})
        self.assertEqual((sample.td, sample.pair, sample.wdl), (None, None, LOSS))

    def test_motif_value_refolds_after_training(self) -> None:
        model = ValueNetwork()
        board = torch.zeros(CELL_COUNT, dtype=torch.uint8)
        board[[55, 56, 57]] = 1
        board[[69, 83, 85]] = 2
        boards = torch.stack([board[list(symmetry)] for symmetry in SYMMETRIES])
        features = model.encode(boards, torch.ones(len(boards), dtype=torch.long))
        optimizer = torch.optim.AdamW(model.parameters())
        model(features).square().mean().backward()
        optimizer.step()
        model = value_from_weights(model.state_dict()).eval()
        self.assertIsInstance(model, ValueNetwork)
        with torch.inference_mode():
            logits = model(features)
            torch.testing.assert_close(logits, logits[:1].expand_as(logits), atol=1e-6, rtol=0)
            mcts = Mcts(Mock(spec=Rules), PolicyNetwork().eval(), model)
            mcts.prepare_inference()
            torch.testing.assert_close(mcts.value_forward(features), logits, atol=1e-6, rtol=0)
            model.output.bias[0] += 1
            mcts.prepare_inference()
            torch.testing.assert_close(mcts.value_forward(features), model(features), atol=1e-6, rtol=0)

    def test_offline_vct_requires_a_verified_attack(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        with Rules(library, 1) as rules:
            fork = [82, 0, 84, 12, 96, 156, 70, 168]
            proof = rules.review_vct(fork)
            self.assertEqual((proof.first_move, proof.verified_plies), (83, 5))
            exhausted = rules.review_vct(fork, nodes=0)
            self.assertIsNone(exhausted.first_move)
            self.assertIsNone(exhausted.verified_plies)
            counterwin = rules.review_vct([82, 27, 84, 28, 96, 29, 70, 30])
            self.assertIsNone(counterwin.verified_plies)

    def test_pipeline_keeps_collecting_and_recovers_a_partial_batch(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            samples = [Sample((0,) * CELL_COUNT, 1, (1,) + (0,) * (CELL_COUNT - 1), WIN)]
            inbox = Queue()
            replay = Replay(10)
            with output_lock(output), SelfplayPipeline(output, 0, Event(), 2, replay, inbox, []) as pipe:
                with self.assertRaisesRegex(RuntimeError, "cannot lock training output"), output_lock(output):
                    pass
                for source in (0, 0, 0, 1, 1):
                    inbox.put((Game([0], "black", samples, source_round=0, final_source_round=source), .1))
                records, metadata = pipe.get(1)
                self.assertTrue(records.is_file())
                self.assertEqual(metadata["source_round"], 0)
                _, following = pipe.get(2)
                self.assertEqual(following["latest_source_round"], 1)
                self.assertGreaterEqual(len(replay), 4)
                pipe.committed(1)
                pipe.committed(2)
            self.assertEqual(len(replay), 5)
            with (output / "pending" / "round-003" / "games.jsonl").open("ab") as partial:
                partial.write(b'{"truncated":')
            inbox = Queue()
            replay = Replay(10)
            with SelfplayPipeline(output, 2, Event(), 2, replay, inbox, []) as restored:
                self.assertEqual(len(replay), 1)
                inbox.put((Game([1], "black", samples, source_round=2, final_source_round=2), .1))
                _, metadata = restored.get(3)
                self.assertEqual(metadata["positions"], 2)
                self.assertEqual(metadata["latest_source_round"], 2)
                restored.committed(3)
            self.assertEqual(list((output / "pending").iterdir()), [])

    def test_shared_weights_publish_both_models_without_mutating_worker_copies(self) -> None:
        context = get_context("spawn")
        policy = {"weight": torch.tensor([1.25], dtype=torch.float64)}
        value = {"weight": torch.tensor([3], dtype=torch.int64)}
        published = PublishedWeights(context.Value("q", 0), policy, value)
        index, snapshot_policy, snapshot_value = published.read_after(-1)
        self.assertEqual(index, 0)
        self.assertIsNone(published.read_after(0))
        policy["weight"].mul_(2)
        value["weight"].add_(1)
        published.publish(1, policy, value)
        current, new_policy, new_value = published.read_after(0)
        self.assertEqual(current, 1)
        self.assertEqual(snapshot_policy["weight"].item(), 1.25)
        self.assertEqual(snapshot_value["weight"].item(), 3)
        torch.testing.assert_close(new_policy["weight"], policy["weight"])
        torch.testing.assert_close(new_value["weight"], value["weight"])

    def test_sample_ratio_rounds_up_to_complete_training_batches(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "selfplay.toml"
            path.write_text("batch_size = 256\ntraining_sample_ratio = 0.75\n", encoding="utf8")
            config = RunConfig.load(path)
            self.assertEqual(config.steps_for_positions(100_000), 293)
            self.assertEqual(config.steps_for_positions(256), 1)
            path.write_text("training_sample_ratio = 0\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "training_sample_ratio"):
                RunConfig.load(path)

    def test_full_opening_pool_does_not_start_empty_games(self) -> None:
        pool = [(10, 11), (12, 13)]
        self.assertIsNone(select_openings([], 0.0, 16, Random(42)))
        picks = select_openings(pool, 1.0, 16, Random(42))
        self.assertEqual(picks, select_openings(pool, 1.0, 16, Random(42)))
        self.assertEqual(len(picks), 16)
        self.assertTrue(all(opening in pool for opening in picks))

    def test_forced_root_move_matches_the_policy_target(self) -> None:
        counts = tuple(7 if move == 9 else 1 if move == 4 else 0 for move in range(CELL_COUNT))
        rules = Mock(spec=Rules)
        rules.search_select.return_value = []
        rules.search_visits.return_value = [(9, counts), (9, counts)]
        rules.search_vct_stats.return_value = [(0, 0, 0, 0)] * len(rules.search_visits.return_value)
        weights = tuple(float(move == 9) for move in range(CELL_COUNT))
        rules.search_play_weights.return_value = [weights, weights]
        rules.search_root_tactics.return_value = [4, None]
        position = Position(bytes(CELL_COUNT), 1, "live")
        roots = [SearchRoot(slot, position, Random(42)) for slot in range(2)]
        mcts = Mcts(rules, PolicyNetwork(), ValueNetwork())
        mcts._evaluate_live = Mock(return_value=torch.ones((2, EVALUATION_WIDTH)))
        forced, normal = mcts.search(roots, 2)
        self.assertEqual(forced, (4, tuple(int(move == 4) for move in range(CELL_COUNT))))
        self.assertEqual(normal, (9, counts))
        self.assertEqual(rules.search_select.call_count, 2)

        rules.search_root_tactics.reset_mock()
        rules.search_play_weights.reset_mock()
        mcts.exploration = None
        self.assertEqual(mcts.search(roots, 2), [(9, counts), (9, counts)])
        rules.search_root_tactics.assert_not_called()
        rules.search_play_weights.assert_not_called()

    def test_selfplay_keeps_the_mcts_policy_target_when_sampling_a_lower_visit_move(self) -> None:
        counts = tuple({9: 12, 5: 4}.get(move, 0) for move in range(CELL_COUNT))
        rules = Mock(spec=Rules)
        rules.search_select.return_value = []
        rules.search_visits.return_value = [(9, counts)]
        rules.search_vct_stats.return_value = [(0, 0, 0, 0)] * len(rules.search_visits.return_value)
        rules.search_play_weights.return_value = [counts]
        rules.search_root_tactics.return_value = [None]
        rng = Mock(spec=Random)
        rng.gammavariate.return_value = 1.0
        rng.choices.return_value = [5]
        root = SearchRoot(0, Position(bytes(CELL_COUNT), 1, "live"), rng)
        mcts = Mcts(rules, PolicyNetwork(), ValueNetwork())
        mcts._evaluate_live = Mock(return_value=torch.ones((1, EVALUATION_WIDTH)))

        self.assertEqual(mcts.search([root], 256), [(5, counts)])
        self.assertEqual(rules.search_select.call_count, 256)

    def test_temperature_transforms_only_the_sampling_weights(self) -> None:
        counts = tuple(8 if move == 2 else 4 if move == 7 else 0 for move in range(CELL_COUNT))
        rng = Mock(spec=Random)
        rng.choices.return_value = [7]
        move = choose_move(2, counts, rng, 0.5)
        weights = rng.choices.call_args.kwargs["weights"]
        self.assertEqual((weights[2], weights[7], weights[0]), (1.0, 0.25, 0.0))
        self.assertEqual((move, counts[2], counts[7]), (7, 8, 4))
        self.assertEqual(choose_move(2, counts, rng, 0), 2)
        rng.choices.assert_called_once()

    def test_deterministic_mcts_keeps_search_parameters_without_randomizing_moves(self) -> None:
        exploration = Exploration(
            cpuct=1.0, cpuct_log=0.45, cpuct_visit_offset=0.01,
            fpu_reduction=0.2, root_fpu_reduction=0.0, nn_policy_temperature=1.1,
        )
        rules = Mock(spec=Rules)
        rules.search_select.return_value = []
        counts = (3, 1) + (0,) * (CELL_COUNT - 2)
        rules.search_visits.return_value = [(0, counts)]
        rules.search_vct_stats.return_value = [(0, 0, 0, 0)] * len(rules.search_visits.return_value)
        mcts = Mcts(rules, PolicyNetwork(), ValueNetwork(), exploration, deterministic=True)
        priors = [float(CELL_COUNT - move) for move in range(CELL_COUNT)]
        mcts._evaluate_live = Mock(return_value=torch.tensor([priors + [0.4, 0.2, 0.4]], dtype=torch.float64))
        rng = Mock(spec=Random)
        root = SearchRoot(0, Position(bytes(CELL_COUNT), 1, "live"), rng)

        self.assertEqual(mcts.search([root], 4), [(0, counts)])

        _, evaluation, parameters = rules.search_start.call_args.args
        self.assertTrue(parameters.verified_vct)
        self.assertEqual((parameters.cpuct, parameters.cpuct_log, parameters.cpuct_visit_offset), (1.0, 0.45, 0.01))
        self.assertEqual((parameters.fpu_reduction, parameters.root_fpu_reduction), (0.2, 0.0))
        weights = torch.tensor(priors, dtype=torch.float64).pow(1 / exploration.root_temperature)
        torch.testing.assert_close(evaluation[0, :CELL_COUNT], weights / weights.sum())
        self.assertEqual(mcts.exploration.nn_policy_temperature, 1.1)
        self.assertEqual(exploration.dirichlet_fraction, 0.25)
        self.assertEqual(rules.search_select.call_count, 4)
        rules.search_root_tactics.assert_not_called()
        self.assertEqual(rng.mock_calls, [])

    def test_katagomo_temperature_softens_the_leaf_prior_only(self) -> None:
        stones = b"\x01" + bytes(CELL_COUNT - 1)
        position = Position(stones, 2, "live")
        mcts = Mcts(Mock(spec=Rules), PolicyNetwork(), ValueNetwork().eval())
        logits = torch.zeros((1, CELL_COUNT))
        logits[0, 1] = 2
        mcts.policy_forward = Mock(return_value=logits)
        with torch.inference_mode():
            baseline = mcts._evaluate_live([position])
            mcts.exploration = Exploration(nn_policy_temperature=1.1)
            softened = mcts._evaluate_live([position])
        self.assertEqual(float(softened[0, 0]), 0)
        self.assertLess(float(softened[0, 1]), float(baseline[0, 1]))
        self.assertGreater(float(softened[0, 2]), float(baseline[0, 2]))
        torch.testing.assert_close(softened[:, CELL_COUNT:], baseline[:, CELL_COUNT:])

    def test_katagomo_root_noise_keeps_total_concentration_and_masks_occupied_cells(self) -> None:
        self.assertAlmostEqual(katagomo_temperature(0, 0.75, 0.15, 6), 0.75)
        self.assertAlmostEqual(katagomo_temperature(12, 0.75, 0.15, 6), 0.229107, places=5)
        self.assertAlmostEqual(katagomo_temperature(168, 0.75, 0.15, 6), 0.15)
        priors = [0.9, 0.099, 0.001] + [0.0] * (CELL_COUNT - 3)
        stones = bytes(3) + b"\x01" * (CELL_COUNT - 3)
        rng = Mock(spec=Random)
        rng.gammavariate.return_value = 1.0
        katagomo_root_prior(priors, stones, rng, 20, Exploration(dirichlet_total_concentration=8.5))
        shapes = [call.args[0] for call in rng.gammavariate.call_args_list]
        self.assertEqual(len(shapes), 3)
        self.assertAlmostEqual(sum(shapes), 8.5)
        self.assertGreater(shapes[0], shapes[2])
        self.assertAlmostEqual(sum(priors[:3]), 1.0)
        self.assertEqual(sum(priors[3:]), 0.0)


class RulesTests(unittest.TestCase):
    def test_training_refuses_a_library_replaced_before_worker_load(self) -> None:
        with TemporaryDirectory() as temporary:
            library = rules_library(Path(temporary))
            library.write_bytes(b"replacement")
            with patch("train.rules.c.CDLL") as loader, self.assertRaisesRegex(RuntimeError, "SHA256"):
                Rules(library, 1, expected_sha256=sha256(b"original").hexdigest())
            loader.assert_not_called()

    def test_seeded_opening_only_records_moves_played_by_search(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        opening = (0, SIZE, 1, SIZE + 2, 2, SIZE + 4, 3, SIZE + 6)
        with Rules(library, 1) as rules:
            mcts = Mcts(rules, PolicyNetwork().eval(), ValueNetwork().eval())
            game, = collect_games(mcts, [42], 8, openings=[opening])
        self.assertEqual(game.moves, [*opening, 4])
        self.assertEqual(game.opening_plies, len(opening))
        sample, = game.samples
        self.assertEqual(sum(stone != 0 for stone in sample.stones), len(opening))
        self.assertEqual(sample.visits, tuple(int(move == 4) for move in range(CELL_COUNT)))
        self.assertEqual((sample.td, sample.pair), (1.0, None))
        self.assertEqual(game.targets, [RootTarget(1.0)])

    def test_ctypes_batched_results_outlive_the_reusable_buffer(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        with Rules(library, 2) as rules:
            first = rules.positions([(0, [0]), (1, [CELL_COUNT - 1])])
            second = rules.positions([(1, [CELL_COUNT - 1, CELL_COUNT - 2]), (0, [])])
            self.assertEqual(first[0].stones[0], 1)
            self.assertEqual(first[1].stones[-2:], bytes([0, 1]))
            self.assertEqual(second[0].stones[-2:], bytes([2, 1]))
            self.assertEqual(second[1].stones, bytes(CELL_COUNT))
            with self.assertRaises(ValueError):
                rules.positions([(0, [0, 0])])
        with self.assertRaises(RuntimeError):
            rules.positions([(0, [])])

    def test_rust_value_codes_match_python_after_branching_and_reset(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        with Rules(library, 2) as rules:
            for paths in (([0, 40, CELL_COUNT - 1], [SIZE, 22]),
                          ([0, 41], [SIZE]), ([], [CELL_COUNT - 1, 0, SIZE - 1])):
                for position in rules.positions(list(enumerate(paths))):
                    codes = torch.frombuffer(bytearray(position.value_codes), dtype=torch.int32)
                    self.assertEqual(codes.tolist(), value_features(position.stones, position.to_move))

    def test_rust_puct_batches_live_leaves_and_caches_terminal_leaves(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        with Rules(library, 2) as rules:
            roots = [(0, [0, SIZE, 1, SIZE + 2, 2, SIZE + 4, 3, SIZE + 6]), (1, [])]
            evaluations = torch.zeros(2, EVALUATION_WIDTH, dtype=torch.float64)
            evaluations[0, 4] = evaluations[1, CELL_COUNT - 1] = 1
            rules.search_start(roots, evaluations)
            for _ in range(3):
                leaves = rules.search_select()
                self.assertEqual(len(leaves), 1)
                self.assertEqual(leaves[0].stones[-1], 1)
                with self.assertRaises(RuntimeError):
                    rules.search_select()
                with self.assertRaises(RuntimeError):
                    rules.search_targets(2)
                rules.search_submit(torch.zeros(1, EVALUATION_WIDTH, dtype=torch.float64))
            (winning_move, first), (opening_move, second) = rules.search_visits(2)
            self.assertEqual((winning_move, opening_move), (4, CELL_COUNT - 1))
            self.assertEqual((first[4], second[-1], sum(first), sum(second)), (3, 3, 3, 3))
            self.assertEqual(rules.search_targets(2), [RootTarget(1.0), RootTarget(0.5)])

class SupervisionTests(unittest.TestCase):
    def test_value_clip_preserves_inference_and_passes_saturated_gradients(self) -> None:
        values = torch.tensor([-2.0, 0.0, 0.5, 1.0, 3.0], requires_grad=True)
        actual = clipped_value_activation(values)
        torch.testing.assert_close(actual, values.clamp(0, 1), rtol=0, atol=0)
        actual.sum().backward()
        torch.testing.assert_close(values.grad, torch.tensor([0.05, 0.05, 1.0, 0.05, 0.05]))

    @torch.inference_mode()
    def test_cpu_policy_layout_preserves_move_logits(self) -> None:
        generator = torch.Generator().manual_seed(19)
        planes = torch.rand(16, 2, CELL_COUNT, generator=generator).round()
        policy = PolicyNetwork().eval()
        original = policy(planes)
        restored = policy_from_weights(policy.state_dict()).eval()
        optimized = restored.cpu_inference()(planes)
        self.assertEqual(original.shape, (16, CELL_COUNT))
        torch.testing.assert_close(optimized, original, rtol=0, atol=3e-6)

    @torch.inference_mode()
    def test_policy_can_distinguish_a_five_completed_by_the_candidate(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        center = SIZE // 2
        candidate = center * SIZE + center
        white = (0, 2, 4, 6)
        paths = []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for sign in (-1, 1):
                step = sign * (dr * SIZE + dc)
                near = [candidate + i * step for i in range(1, 4)]
                for far in (candidate + 4 * step, CELL_COUNT - 1):
                    paths.append([cell for pair in zip([*near, far], white, strict=True) for cell in pair])
        with Rules(library, len(paths)) as rules:
            before = rules.positions(list(enumerate(paths)))
            after = rules.positions([(slot, [*path, candidate]) for slot, path in enumerate(paths)])
        self.assertEqual([position.outcome for position in before], ["live"] * len(paths))
        self.assertEqual([position.outcome for position in after], ["black", "live"] * (len(paths) // 2))

        # Positive weights let the test distinguish a missing connection from
        # a connection blocked by a randomly initialized ReLU.
        policy = PolicyNetwork().eval()
        for parameter in policy.parameters():
            parameter.fill_(1 / 32 if parameter.ndim > 1 else 0)
        stones = torch.tensor([list(position.stones) for position in before])
        planes = policy_planes(stones, torch.ones(len(paths), dtype=torch.long))
        for forward in (policy, policy.cpu_inference()):
            logits = forward(planes)[:, candidate]
            self.assertTrue(torch.all(logits[::2] > logits[1::2]).item())

    def test_batched_value_features_match_scalar_codes(self) -> None:
        board = (1, 2) + (0,) * (CELL_COUNT - 4) + (2, 1)
        stones = [board, board, (0,) * CELL_COUNT]
        turns = [1, 2, 1]
        expected = [value_features(cells, turn) for cells, turn in zip(stones, turns, strict=True)]
        self.assertEqual(
            batch_value_features(torch.tensor(stones), torch.tensor(turns)).tolist(), expected
        )

    @torch.inference_mode()
    def test_live_positions_share_a_forward(self) -> None:
        policy = PolicyNetwork()
        value = ValueNetwork()
        calls = []
        for model in (policy, value):
            model.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        mcts = Mcts(Mock(spec=Rules), policy, value)
        first = bytes([1]) + bytes(CELL_COUNT - 1)
        second = bytes([1, 2]) + bytes(CELL_COUNT - 2)
        a, b = mcts._evaluate_live([
            Position(first, 2, "live"),
            Position(second, 1, "live"),
        ])
        self.assertEqual(calls, [2, 2])
        self.assertEqual(a[0].item(), 0.0)
        self.assertEqual(b[:2].tolist(), [0.0, 0.0])
        self.assertAlmostEqual(b[:CELL_COUNT].sum().item(), 1, delta=1e-6)
        self.assertEqual(b.numel(), CELL_COUNT + 3)
        self.assertAlmostEqual(b[CELL_COUNT:].sum().item(), 1, delta=1e-6)

class LoopTests(unittest.TestCase):
    def test_training_loss_plateau_uses_a_full_window_and_tracks_improvements(self) -> None:
        tracker = TrainingPlateau(EarlyStopConfig(window=2, patience=2, min_delta=0.25))
        tracker.observe(1, 4.0)
        self.assertIsNone(tracker.average)
        tracker.observe(2, 4.0)
        tracker.observe(3, 3.75)
        self.assertEqual((tracker.best_round, tracker.stale_rounds), (2, 1))
        tracker.observe(4, 3.75)
        self.assertEqual((tracker.best_round, tracker.stale_rounds), (4, 0))
        tracker.observe(5, 3.75)
        self.assertFalse(tracker.stopped)
        tracker.observe(6, 3.75)
        self.assertTrue(tracker.stopped)

    def test_config_defaults_and_relative_output(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.toml"
            path.write_text('output = "results"\n', encoding="utf-8")
            config = RunConfig.load(path)
            self.assertEqual(config.output, Path(temporary) / "results")
            self.assertEqual((config.simulations, config.replay_capacity), (128, 500_000))
            self.assertEqual(config.torch_threads, 4)
            self.assertEqual(config.exploration, Exploration())
            path.write_text("simulations = 0", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "simulations"):
                RunConfig.load(path)

    def test_training_builds_only_implicit_rules_and_uses_the_cargo_artifact(self) -> None:
        with TemporaryDirectory() as temporary, patch("train.run_config.subprocess.run") as cargo:
            root = Path(temporary)
            toml = root / "run.toml"
            toml.write_text("", encoding="utf-8")
            default = RunConfig.load(toml).rules_lib
            cargo.assert_not_called()
            artifact = rules_library(root / "separate-cargo-target" / "release")
            cargo.return_value.stdout = json.dumps({
                "reason": "compiler-artifact", "target": {"kind": ["cdylib"]},
                "filenames": [str(artifact)],
            })
            self.assertEqual(RunConfig.load(toml).training_rules_library(), artifact)
            cargo.assert_called_once()
            command = cargo.call_args.args[0]
            self.assertEqual(command[:5], ["cargo", "build", "--release", "-p", "wuziqi-rules"])
            self.assertEqual(cargo.call_args.kwargs["cwd"], Path(__file__).resolve().parents[1])

            cargo.side_effect = CalledProcessError(101, command)
            with self.assertRaises(CalledProcessError):
                RunConfig.load(toml).training_rules_library()
            cargo.reset_mock()
            toml.write_text(f"rules_lib = {json.dumps(str(default))}\n", encoding="utf-8")
            self.assertEqual(RunConfig.load(toml).training_rules_library(), default)
            cargo.assert_not_called()

    def test_contended_training_does_not_build_rules(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            toml = root / "run.toml"
            toml.write_text('output = "."\n', encoding="utf-8")
            with (output_lock(root), patch("sys.argv", ["selfplay", "--config", str(toml)]),
                  patch("train.run_config.subprocess.run") as cargo,
                  self.assertRaisesRegex(RuntimeError, "cannot lock training output")):
                train_main()
            cargo.assert_not_called()

    def test_exploration_table_parses_overrides_and_validates_limits(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.toml"
            path.write_text(
                "[exploration]\ntemperature = 0.9\nroot_temperature_final = 1.3\n"
                "dirichlet_fraction = 0.5\n", encoding="utf-8",
            )
            self.assertEqual(
                RunConfig.load(path).exploration,
                Exploration(temperature=0.9, root_temperature_final=1.3,
                            dirichlet_fraction=0.5),
            )
            path.write_text("[exploration]\ndirichlet_fraction = 1.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dirichlet_fraction"):
                RunConfig.load(path)

    def test_replay_overwrites_oldest_positions_and_preserves_visit_counts(self) -> None:
        samples = [
            Sample((0,) * CELL_COUNT, 1, (visits, 256 - visits) + (0,) * (CELL_COUNT - 2), WIN)
            for visits in range(128, 133)
        ]
        replay = Replay(2)
        replay.extend(samples[:3])
        replay.extend(samples[3:])
        self.assertEqual(len(replay), 2)
        rng = Mock(spec=Random)
        rng.randrange.side_effect = [0, 1]
        self.assertEqual([replay.sample(rng), replay.sample(rng)], samples[-2:])
        rebuilt = Replay(2)
        rebuilt.extend(samples[-2:])
        left, right = Random(10), Random(10)
        self.assertEqual(
            [replay.sample(left) for _ in range(10)], [rebuilt.sample(right) for _ in range(10)]
        )

class EvaluationTests(unittest.TestCase):
    def test_openings_are_distinct_even_after_rotation_and_reflection(self) -> None:
        openings = opening_pairs(64, 42)
        self.assertEqual(openings, opening_pairs(64, 42))
        unique = {min((mapping[a], mapping[b]) for mapping in SYMMETRIES) for a, b in openings}
        self.assertEqual(len(unique), 64)

    def test_paired_intervals_detect_clear_wins_and_keep_uncertainty(self) -> None:
        win_lower, _ = paired_score_interval([(1, 1)] * 32, 0.975, 42)
        draw_lower, draw_upper = paired_score_interval([(0, 0)] * 32, 0.975, 42)
        mixed_lower, mixed_upper = paired_score_interval([(1, 1), (-1, -1)] * 16, 0.975, 42)
        self.assertGreater(win_lower, 0.55)
        self.assertLess(draw_lower, 0.5)
        self.assertGreater(draw_upper, 0.5)
        self.assertLess(mixed_lower, draw_lower)
        self.assertGreater(mixed_upper, draw_upper)

    def test_fixtures_are_reproducible_and_swap_the_models_on_each_opening(self) -> None:
        fixtures = fixtures_for(16, 42)
        self.assertEqual(fixtures, fixtures_for(16, 42))
        self.assertEqual(len({fixture.opening for fixture in fixtures}), 16)
        for black, white in zip(fixtures[::2], fixtures[1::2], strict=True):
            self.assertEqual((black.pair, black.opening), (white.pair, white.opening))
            self.assertEqual((black.new_player, white.new_player), (1, 2))

    def test_color_routing_and_budget_are_identical_in_both_games(self) -> None:
        rules = Mock(spec=Rules)
        rules.positions.side_effect = lambda paths: [
            Position(bytes(CELL_COUNT), 1 + len(moves) % 2, "live" if len(moves) < 4 else "black")
            for _, moves in paths
        ]
        old, new = Mock(spec=Mcts), Mock(spec=Mcts)
        old.rules = new.rules = rules
        new.search.side_effect = lambda turns, _: [(0, ()) for root in turns]
        old.search.side_effect = lambda turns, _: [(1, ()) for root in turns]
        fixtures = fixtures_for(1, 42)
        matches = play_matches(old, new, fixtures, 2)
        self.assertEqual([match.moves[2:] for match in matches], [[0, 1], [1, 0]])
        for engine in (old, new):
            self.assertEqual([call.args[1] for call in engine.search.call_args_list], [128, 128])
        self.assertEqual(SIMULATIONS, 128)
        summary = summarize(matches)
        self.assertEqual((summary["wins"], summary["draws"], summary["losses"]), (1, 0, 1))
        self.assertEqual(summary["win_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
