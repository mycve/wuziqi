import json
from pathlib import Path
from multiprocessing import get_context
from queue import Queue
from random import Random
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock

import torch

from .evaluate import SIMULATIONS, fixtures_for, opening_pairs, paired_score_interval, play_matches, summarize
from .mcts import Mcts, SearchRoot, choose_move, katagomo_root_prior, katagomo_temperature, sample_guarded
from .policy import DilatedPolicyNetwork, PolicyNetwork, SplitPolicyNetwork, policy_from_weights, policy_planes
from .replay import Replay, Sample
from .rules import (
    CELL_COUNT, EVALUATION_WIDTH, FORCED_LOSS, NO_LOSS_PROVEN, POLICY_WEIGHTS,
    PROOF_EXHAUSTED, SIZE, SYMMETRIES, VECTOR_POLICY_WEIGHTS, WIN, Position, Rules, rules_library,
)
from .run_config import EarlyStopConfig, Exploration, RunConfig
from .selfplay import TrainingPlateau, select_openings, train_batch
from .selfplay_games import Game, PublishedWeights, collect_games, write_games
from .selfplay_pipeline import SelfplayPipeline, output_lock
from .sparse_policy import SparsePolicyNetwork, logits_for
from .value import (
    CenteredValueNetwork, D4ValueNetwork, MotifValueNetwork, ThreatValueNetwork, ValueNetwork,
    batch_value_features, clipped_value_activation, value_features, value_from_weights,
)


class MctsTests(unittest.TestCase):
    def test_motif_value_refolds_after_training(self) -> None:
        model = MotifValueNetwork()
        board = torch.zeros(CELL_COUNT, dtype=torch.uint8)
        board[[55, 56, 57]] = 1
        board[[69, 83, 85]] = 2
        boards = torch.stack([board[list(symmetry)] for symmetry in SYMMETRIES])
        features = model.encode(boards, torch.ones(len(boards), dtype=torch.long))
        optimizer = torch.optim.AdamW(model.parameters())
        model(features).square().mean().backward()
        optimizer.step()
        model = value_from_weights(model.state_dict()).eval()
        self.assertIsInstance(model, MotifValueNetwork)
        with torch.inference_mode():
            logits = model(features)
            torch.testing.assert_close(logits, logits[:1].expand_as(logits), atol=1e-6, rtol=0)
            weights, _ = model.export_accumulator()
            self.assertTrue(torch.equal(weights, weights[model.reverse_codes]))
            mcts = Mcts(Mock(spec=Rules), PolicyNetwork().eval(), model)
            mcts.prepare_inference()
            torch.testing.assert_close(mcts.value_forward(features), logits, atol=1e-6, rtol=0)
            model.output.bias[0] += 1
            mcts.prepare_inference()
            torch.testing.assert_close(mcts.value_forward(features), model(features), atol=1e-6, rtol=0)

    def test_d4_value_shares_reversed_windows_and_round_trips(self) -> None:
        model = D4ValueNetwork()
        model.initialize_centered(CenteredValueNetwork().state_dict())
        model.eval()
        board = torch.zeros(CELL_COUNT, dtype=torch.uint8)
        board[[56, 71, 84]] = 1
        board[[57, 72, 83]] = 2
        inputs = torch.stack([board[list(symmetry)] for symmetry in SYMMETRIES])
        turns = torch.ones(len(inputs), dtype=torch.long)
        with torch.inference_mode():
            wdl = model(model.encode(inputs, turns)).softmax(dim=1)
            torch.testing.assert_close(wdl, wdl[:1].expand_as(wdl), atol=1e-6, rtol=0)
            weights, bias = model.export_accumulator()
            self.assertTrue(torch.equal(weights, weights[model.reverse_codes]))
            restored = value_from_weights(model.state_dict())
            self.assertIsInstance(restored, D4ValueNetwork)
            restored_weights, restored_bias = restored.export_accumulator()
            self.assertTrue(torch.equal(weights, restored_weights))
            self.assertTrue(torch.equal(bias, restored_bias))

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

    def test_pipeline_archives_legacy_pending_batches(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            games = [Game([0], "black", [])]
            for index, source in ((2, 0), (3, 1)):
                path = output / "pending" / f"round-{index:03d}"
                path.mkdir(parents=True)
                write_games(path / "games.jsonl", games)
                (path / "metadata.json").write_text(json.dumps({"source_round": source}), encoding="utf-8")

            inbox = Queue()
            with SelfplayPipeline(output, 1, Event(), 1, Replay(8), inbox, []) as pipe:
                inbox.put((Game([0], "black", [], source_round=1, final_source_round=1), .1))
                self.assertEqual(pipe.get(2)[1]["source_round"], 1)
                pipe.committed(2)
            archived = list((output / "pending").glob("stale-*/round-*/games.jsonl"))
            self.assertEqual(sorted(path.parent.name for path in archived), ["round-002", "round-003"])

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

    def test_cpu_value_inference_sums_the_same_embeddings(self) -> None:
        model = ValueNetwork()
        generator = torch.Generator().manual_seed(42)
        positions = torch.randint(4096, (4, 953), generator=generator, dtype=torch.int32)
        expected = model.sum_embeddings(positions).detach()
        with torch.inference_mode():
            actual = model.sum_embeddings(positions)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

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
        mcts = Mcts(rules, PolicyNetwork(), ValueNetwork(), exploration, deterministic=True)
        priors = [float(CELL_COUNT - move) for move in range(CELL_COUNT)]
        mcts._evaluate_live = Mock(return_value=torch.tensor([priors + [0.4, 0.2, 0.4]], dtype=torch.float64))
        rng = Mock(spec=Random)
        root = SearchRoot(0, Position(bytes(CELL_COUNT), 1, "live"), rng)

        self.assertEqual(mcts.search([root], 4), [(0, counts)])

        _, evaluation, parameters = rules.search_start.call_args.args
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
    def test_vector_policy_matches_python_after_native_play_and_undo(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        weights = torch.randn(VECTOR_POLICY_WEIGHTS, generator=torch.Generator().manual_seed(41)) * 0.1
        with Rules(library, 1) as rules:
            rules.enable_sparse(weights)
            for path in ([0, 40, CELL_COUNT - 1], [0, 21], [], [SIZE + 4, 23, 42, 15]):
                position, = rules.positions([(0, path)])
                cells = torch.tensor([list(position.stones)], dtype=torch.uint8)
                relative = (cells == position.to_move).byte() + 2 * (cells == 3 - position.to_move).byte()
                expected = logits_for(weights, rules.sparse_patterns(relative))
                expected = expected.masked_fill(cells != 0, -torch.inf).softmax(dim=1).squeeze(0)
                actual = torch.frombuffer(bytearray(position.sparse_priors), dtype=torch.float32)
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)

    def test_seeded_opening_only_records_moves_played_by_search(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        opening = (0, SIZE, 1, SIZE + 2, 2, SIZE + 4, 3, SIZE + 6)
        with Rules(library, 1) as rules:
            mcts = Mcts(rules, None, ValueNetwork().eval(), sparse_weights=torch.zeros(POLICY_WEIGHTS))
            game, = collect_games(mcts, [42], 8, openings=[opening])
        self.assertEqual(game.moves, [*opening, 4])
        self.assertEqual(game.opening_plies, len(opening))
        sample, = game.samples
        self.assertEqual(sum(stone != 0 for stone in sample.stones), len(opening))
        self.assertEqual(sample.visits, tuple(int(move == 4) for move in range(CELL_COUNT)))

    def test_sampling_proves_a_loss_and_can_keep_the_original_on_timeout(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        moves = [0, SIZE, 1, SIZE + 2, 2, SIZE + 4, 3]
        with Rules(library, 1) as rules:
            self.assertEqual(
                rules.sampling_proofs(moves, [5, 4]), bytes((FORCED_LOSS, NO_LOSS_PROVEN)),
            )
            self.assertEqual(rules.sampling_proofs(moves, [5, 4], micros=0), bytes((2, 2)))
            position, = rules.positions([(0, moves)])
            root = SearchRoot(0, position, Random(42), moves)
            visits = tuple(20 if i == 5 else 236 if i == 4 else 0 for i in range(CELL_COUNT))
            state = root.rng.getstate()
            self.assertEqual(sample_guarded(rules, root, 5, visits),
                             (4, tuple(236 if i == 4 else 0 for i in range(CELL_COUNT))))
            self.assertEqual(root.rng.getstate(), state)
            timeout = Mock(spec=Rules)
            timeout.sampling_proofs.return_value = bytes((FORCED_LOSS, PROOF_EXHAUSTED))
            self.assertEqual(sample_guarded(timeout, root, 5, visits), (5, visits))

    def test_sparse_training_refreshes_native_priors_on_reusing_a_board(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        policy, value = SparsePolicyNetwork(), ValueNetwork()
        policy_optimizer = torch.optim.AdamW(policy.parameters())
        value_optimizer = torch.optim.AdamW(value.parameters())
        center = CELL_COUNT // 2
        visits = tuple(256 if index == center else 0 for index in range(CELL_COUNT))
        sample = Sample((0,) * CELL_COUNT, 1, visits, WIN)
        with Rules(library, 1) as rules:
            mcts = Mcts(rules, None, value, sparse_weights=policy.weights.detach())
            before, = rules.positions([(0, [])])
            train_batch(policy, value, policy_optimizer, value_optimizer, [sample], rules)
            mcts.prepare_inference()
            after, = rules.positions([(0, [])])
        previous = torch.frombuffer(bytearray(before.sparse_priors), dtype=torch.float32)
        updated = torch.frombuffer(bytearray(after.sparse_priors), dtype=torch.float32)
        self.assertGreater(updated[center], previous[center])

    def test_sparse_policy_matches_full_encoding_and_reuses_forced_defense(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        weights = torch.randn(POLICY_WEIGHTS, generator=torch.Generator().manual_seed(24)) * 0.1
        with Rules(library, 1) as rules:
            rules.enable_sparse(weights)
            for moves in ([0, 40, CELL_COUNT - 1], [0, 41], [], [SIZE + 4, 23, 42, 15]):
                position, = rules.positions([(0, moves)])
                cells = torch.tensor([list(position.stones)], dtype=torch.uint8)
                relative = (cells == position.to_move).byte() + 2 * (cells == 3 - position.to_move).byte()
                expected = logits_for(weights, rules.sparse_patterns(relative))
                expected = expected.masked_fill(cells != 0, -torch.inf).softmax(dim=1).squeeze(0)
                actual = torch.frombuffer(bytearray(position.sparse_priors), dtype=torch.float32)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            threat = [0, SIZE, 1, SIZE + 2, 2, SIZE + 4, 3]
            position, = rules.positions([(0, threat)])
            self.assertEqual(position.required_block, 4)
            self.assertGreater(torch.frombuffer(bytearray(position.sparse_priors), dtype=torch.float32)[4], 0.99)
            position, = rules.positions([(0, threat + [4])])
            self.assertIsNone(position.required_block)
            position, = rules.positions([(0, [0, SIZE, 1, SIZE + 1, 2, SIZE + 2, 3, SIZE + 3])])
            self.assertIsNone(position.required_block)
            self.assertGreater(torch.frombuffer(bytearray(position.sparse_priors), dtype=torch.float32)[4], 0.99)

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

    def test_rust_threat_counts_match_python_after_branching(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        model = ThreatValueNetwork()
        path = [82, 0, 83, 2, 85, 4, 86, 6, 58, 8, 71, 10, 97, 12, 110]
        with Rules(library, 1) as rules:
            rules.enable_value_threats()
            for moves in (path, path[:-1], path[:-2] + [109], path[:6], []):
                position, = rules.positions([(0, moves)])
                counts = model.threat_counts(torch.tensor([list(position.stones)]), torch.tensor([position.to_move]))
                self.assertEqual(list(position.value_threats), counts[0].tolist())
                self.assertEqual(bool(counts.any()), len(moves) >= 6)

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
                rules.search_submit(torch.zeros(1, EVALUATION_WIDTH, dtype=torch.float64))
            (winning_move, first), (opening_move, second) = rules.search_visits(2)
            self.assertEqual((winning_move, opening_move), (4, CELL_COUNT - 1))
            self.assertEqual((first[4], second[-1], sum(first), sum(second)), (3, 3, 3, 3))

class SupervisionTests(unittest.TestCase):
    def test_value_clip_preserves_inference_and_passes_saturated_gradients(self) -> None:
        values = torch.tensor([-2.0, 0.0, 0.5, 1.0, 3.0], requires_grad=True)
        actual = clipped_value_activation(values)
        torch.testing.assert_close(actual, values.clamp(0, 1), rtol=0, atol=0)
        actual.sum().backward()
        torch.testing.assert_close(values.grad, torch.tensor([0.05, 0.05, 1.0, 0.05, 0.05]))

    @torch.inference_mode()
    def test_split_policy_restores_and_uses_distinct_root_and_leaf_priors(self) -> None:
        policy = policy_from_weights(SplitPolicyNetwork().state_dict()).eval()
        self.assertIsInstance(policy, SplitPolicyNetwork)
        mcts = Mcts(Mock(spec=Rules), policy, ValueNetwork().eval())
        mcts.prepare_inference()
        stones = bytes([1] + [0] * (CELL_COUNT - 1))
        position = Position(stones, 2, "live")
        cells = torch.tensor([list(stones)])
        planes = policy_planes(cells, torch.tensor([2]))
        priors = []
        for root, network in ((False, policy.leaf), (True, policy.root)):
            output = mcts._evaluate_live([position], root=root)
            expected = network(planes).masked_fill(cells != 0, -torch.inf).softmax(dim=1)
            torch.testing.assert_close(output[:, :CELL_COUNT].float(), expected, atol=3e-6, rtol=0)
            priors.append(output)
        torch.testing.assert_close(priors[0][:, CELL_COUNT:], priors[1][:, CELL_COUNT:])
        self.assertFalse(torch.equal(priors[0][:, :CELL_COUNT], priors[1][:, :CELL_COUNT]))

    @torch.inference_mode()
    def test_dilated_policy_restores_and_shares_one_root_and_leaf_network(self) -> None:
        policy = DilatedPolicyNetwork().eval()
        restored = policy_from_weights(policy.state_dict()).eval()
        self.assertIsInstance(restored, DilatedPolicyNetwork)
        self.assertEqual(sum(p.numel() for p in restored.parameters()), 61633)
        self.assertEqual([block.conv[2].dilation[0] for block in restored.trunk[2:]], [1, 2] * 4)
        mcts = Mcts(Mock(spec=Rules), restored, ValueNetwork().eval())
        mcts.prepare_inference()
        stones = bytes([1] + [0] * (CELL_COUNT - 1))
        position = Position(stones, 2, "live")
        cells = torch.tensor([list(stones)])
        expected = policy(policy_planes(cells, torch.tensor([2]))).div(
            mcts.exploration.nn_policy_temperature
        ).masked_fill(cells != 0, -torch.inf).softmax(dim=1)
        for root in (False, True):
            actual = mcts._evaluate_live([position], root=root)[:, :CELL_COUNT].float()
            torch.testing.assert_close(actual, expected, rtol=0, atol=3e-6)

    @torch.inference_mode()
    def test_cpu_policy_layout_preserves_move_logits(self) -> None:
        generator = torch.Generator().manual_seed(19)
        planes = torch.rand(16, 2, CELL_COUNT, generator=generator).round()
        for channels, groups in ((24, 1), (32, 1), (64, 8)):
            with self.subTest(channels=channels, groups=groups):
                policy = PolicyNetwork(channels=channels, groups=groups).eval()
                original = policy(planes)
                restored = PolicyNetwork.from_weights(policy.state_dict()).eval()
                optimized = restored.cpu_inference()(planes)
                self.assertEqual(original.shape, (16, CELL_COUNT))
                torch.testing.assert_close(optimized, original, rtol=0, atol=3e-6)

    @torch.inference_mode()
    def test_d4_root_and_leaf_policy_transform_logits_with_the_board(self) -> None:
        torch.manual_seed(31)
        policy = policy_from_weights(SplitPolicyNetwork(d4=True).state_dict()).eval()
        planes = torch.rand(3, 2, CELL_COUNT).round()
        for network in (policy.leaf, policy.root):
            fast = network.cpu_inference()
            reference = network(planes)
            torch.testing.assert_close(fast(planes), reference, rtol=0, atol=3e-6)
            for symmetry in SYMMETRIES:
                expected = reference[:, symmetry]
                torch.testing.assert_close(network(planes[:, :, symmetry]), expected, rtol=0, atol=3e-6)
                torch.testing.assert_close(fast(planes[:, :, symmetry]), expected, rtol=0, atol=3e-6)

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

    def test_exploration_table_parses_overrides_and_validates_limits(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.toml"
            path.write_text(
                "[exploration]\ntemperature = 0.9\nroot_temperature_final = 1.3\n"
                "dirichlet_fraction = 0.5\nvcf_sampling_guard = true\n", encoding="utf-8",
            )
            self.assertEqual(
                RunConfig.load(path).exploration,
                Exploration(temperature=0.9, root_temperature_final=1.3,
                            dirichlet_fraction=0.5, vcf_sampling_guard=True),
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
