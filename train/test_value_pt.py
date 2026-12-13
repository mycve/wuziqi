import ctypes as c
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from .forecast import Forecast, SCALE
from .policy import PolicyNetwork
from .replay import Sample
from .rules import CELL_COUNT, DRAW, RulePath, rules_library
from .selfplay import ValueLossMeter, forecast_losses, outcome_logit, save_round, update_teacher, validate
from .value import ValueNetwork, load_value


class ValueCheckpointTests(unittest.TestCase):
    def test_value_breakdown_preserves_unweighted_terminal_loss_and_sums_to_objective(self) -> None:
        value, teacher = Mock(spec=Forecast), Mock(spec=Forecast)
        boards = torch.zeros(2, CELL_COUNT, dtype=torch.uint8)
        batch = [Sample((), 1, (), DRAW, 0.8, (0, 1, 0.2)), Sample((), 2, (), 0)]
        wdl = torch.tensor([s.wdl for s in batch])
        full = torch.tensor([[0., 1., 0.], [-1., 0., 2.], [0., 0., 0.], [0., 0., 0.]], requires_grad=True)
        base = torch.zeros_like(full)
        policy = torch.zeros(4, CELL_COUNT)
        value.joint.return_value = full, policy, base
        teacher.joint.return_value = full.detach() + torch.tensor([1., 0., 0.]), policy
        meter = ValueLossMeter()
        _, loss = forecast_losses(value, boards, batch, wdl, policy[:2].softmax(1), teacher, meter)
        metrics = meter.metrics()
        parts = metrics["value_loss_parts"]
        ce = torch.nn.functional.cross_entropy(full[:2], wdl, reduction="none")
        self.assertAlmostEqual(metrics["value_terminal_loss"], ce.mean().item())
        self.assertAlmostEqual(metrics["value_base_terminal_loss"], torch.log(torch.tensor(3.)).item())
        self.assertAlmostEqual(parts["full_terminal"], ((0.65 * ce[0] + ce[1]) / 2).item(), places=6)
        self.assertAlmostEqual(parts["full_td"], 0.35 * torch.log(torch.tensor(2.)).item() / 2)
        self.assertAlmostEqual(parts["full_pair"], 0.25 * 0.2**2)
        self.assertAlmostEqual(parts["base_pair"], 0.25 * parts["full_pair"])
        self.assertGreater(parts["full_kl"], 0)
        self.assertGreater(parts["base_kl"], 0)
        self.assertAlmostEqual(sum(parts.values()), loss.item(), places=6)
        self.assertFalse(meter.totals.requires_grad)

    def test_validation_breakdown_weights_short_last_batch_and_omits_teacher(self) -> None:
        value = Mock(spec=Forecast)
        value.encode.side_effect = lambda stones, turns: stones
        logits = torch.tensor([[1., 0., -1.]])
        value.joint.side_effect = lambda boards, **_: (
            logits.expand(len(boards), 3), torch.zeros(len(boards), CELL_COUNT), logits.expand(len(boards), 3),
        )
        batch = [Sample((0,) * CELL_COUNT, 1, (1,) * CELL_COUNT, wdl) for wdl in (0, 0, 2)]
        meter = ValueLossMeter()
        _, loss = validate(Mock(), value, batch, 2, meter)
        metrics = meter.metrics("validation_")
        parts = metrics["validation_value_loss_parts"]
        expected = torch.nn.functional.cross_entropy(logits.expand(3, 3), torch.tensor([0, 0, 2]))
        self.assertAlmostEqual(metrics["validation_value_terminal_loss"], expected.item(), places=6)
        self.assertEqual(parts["full_td"], 0)
        self.assertEqual(parts["full_pair"], 0)
        self.assertNotIn("full_kl", parts)
        self.assertAlmostEqual(sum(parts.values()), loss, places=6)

    def test_both_value_heads_learn_white_defence_from_opponent_children(self) -> None:
        boards = torch.zeros(1, CELL_COUNT, dtype=torch.uint8)
        boards[0, :3] = torch.tensor([2, 1, 2])
        batch = [Sample((), 2, (), DRAW, 0.75, (3, 4, 0.2))]
        value = Mock(spec=Forecast)
        full = torch.zeros(3, 3, requires_grad=True)
        base = torch.zeros_like(full, requires_grad=True)
        value.joint.return_value = full, torch.zeros(3, CELL_COUNT), base
        visits = torch.full((1, CELL_COUNT), 1 / CELL_COUNT)
        _, loss = forecast_losses(value, boards, batch, torch.tensor([DRAW]), visits)
        children = value.joint.call_args.args[0][1:, :5]
        self.assertEqual(children.tolist(), [[1, 2, 1, 2, 0], [1, 2, 1, 0, 2]])
        loss.backward()
        for logits in (full, base):
            grad = logits.grad
            self.assertLess(grad[0, 0], grad[0, 2])
            self.assertGreater(grad[1, 0], 0)
            self.assertLess(grad[2, 0], 0)
        wdl = torch.tensor([[1., 2., 3.], [-1., 0., 2.]])
        torch.testing.assert_close(outcome_logit(wdl).sigmoid(), wdl.softmax(1) @ torch.tensor([1., .5, 0.]))

    def test_teacher_preserves_parent_and_candidate_distributions_without_gradients(self) -> None:
        value, teacher = Mock(spec=Forecast), Mock(spec=Forecast)
        boards = torch.zeros(1, CELL_COUNT, dtype=torch.uint8)
        batch = [Sample((), 1, (), DRAW, 0.5, (0, 1, 0.2))]
        visits = torch.full((1, CELL_COUNT), 1 / CELL_COUNT)
        wdl = torch.tensor([DRAW])
        full = torch.zeros(3, 3, requires_grad=True)
        base = torch.zeros_like(full, requires_grad=True)
        policy = torch.zeros(3, CELL_COUNT, requires_grad=True)
        value.joint.return_value = full, policy, base
        old = torch.tensor([[0., 0., 0.], [0., 0., 2.], [2., 0., 0.]], requires_grad=True)
        prior = torch.zeros_like(policy)
        prior[0, 0] = 2
        teacher.joint.return_value = old, prior.requires_grad_()
        control = forecast_losses(value, boards, batch, wdl, visits)
        current = forecast_losses(value, boards, batch, wdl, visits, teacher)
        penalty = sum(current) - sum(control)
        self.assertGreater(penalty.item(), 0)
        penalty.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(prior.grad)
        self.assertLess(policy.grad[0, 0], 0)
        for logits in (full, base):
            self.assertLess(logits.grad[1, 2], 0)
            self.assertLess(logits.grad[2, 0], 0)
            torch.testing.assert_close(logits.grad[0], torch.zeros(3), atol=1e-6, rtol=0)

    def test_teacher_decay_follows_positions_and_only_optimizer_checkpoint_keeps_it(self) -> None:
        value = Forecast()
        teacher = deepcopy(value).eval().requires_grad_(False)
        with torch.no_grad():
            value.lines.fill_(1)
        update_teacher(teacher, value, 3, 10)
        update_teacher(teacher, value, 7, 10)
        torch.testing.assert_close(teacher.lines, torch.full_like(value.lines, 0.5))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "round-001"
            self.assertTrue(save_round(
                output, [], {}, value.tower, value,
                torch.optim.AdamW(value.tower.parameters()), torch.optim.AdamW(value.correction.parameters()),
                teacher=teacher,
            ))
            saved = torch.load(output / "optimizers.pt", weights_only=True)
            restored = Forecast()
            restored.load_state_dict(saved["teacher"])
            torch.testing.assert_close(restored.lines, teacher.lines)
            weights = torch.load(output / "value.pt", weights_only=True)
            self.assertEqual(weights.keys(), value.state_dict().keys())
            torch.testing.assert_close(weights["lines"], value.lines)

    def test_forecast_quantizes_without_discarding_small_updates(self) -> None:
        model = Forecast()
        with torch.no_grad():
            model.lines[0, :6] = torch.tensor([-5000., -1.5, -.5, .5, 1.5, 5000.]) / SCALE
            expected = torch.tensor([-4095., -2., 0., 0., 2., 4095.]) / SCALE
            torch.testing.assert_close(model._quantized_lines()[0, :6], expected, rtol=0, atol=0)
            model.lines.add_(.25 / SCALE)
            restored = Forecast()
            restored.load_state_dict(model.state_dict())
            self.assertEqual(restored.lines[1, 0].item(), .25 / SCALE)
            restored.lines.add_(.375 / SCALE)
            self.assertEqual(restored._quantized_lines()[1, 0].item(), 1 / SCALE)

    def test_forecast_policy_does_not_backpropagate_into_value_table(self) -> None:
        model = Forecast()
        with torch.no_grad():
            model.lines.fill_(7.25 / SCALE)
            model.head[0].weight.fill_(1 / 32)
            model.head[0].bias.zero_()
            model.head[2].weight.fill_(1 / 32)
        board = torch.zeros(1, CELL_COUNT, dtype=torch.uint8)
        board[0, 84] = 1
        wdl, policy, raw = model.joint(board, return_base=True)
        with torch.inference_mode():
            cached = model.cpu_inference()(board, return_base=True)
            torch.testing.assert_close(cached, (wdl, policy, raw))
        policy[0, 0].backward()
        self.assertIsNone(model.lines.grad)
        self.assertIsNotNone(model.tower.policy.weight.grad)
        raw.sum().backward()
        self.assertGreater(model.lines.grad.abs().sum().item(), 0)
        self.assertGreater(model.head[0].weight.grad.abs().sum().item(), 0)

    def test_training_round_saves_pytorch_checkpoints(self) -> None:
        policy, value = PolicyNetwork(), ValueNetwork()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "round-001"
            self.assertTrue(save_round(
                output, [], {}, policy, value,
                torch.optim.AdamW(policy.parameters()), torch.optim.AdamW(value.parameters()),
            ))
            restored = load_value(output / "value.pt")
            torch.testing.assert_close(restored.output.weight, value.output.weight)
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"games.jsonl", "metrics.json", "optimizers.pt", "policy.pt", "value.pt"},
            )

    def test_rust_search_accepts_unexported_motif_checkpoint(self) -> None:
        library = rules_library(Path(__file__).resolve().parents[1] / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")

        class SearchScore(c.Structure):
            _fields_ = [("score", c.c_int32), ("depth", c.c_uint8)]

        rules = c.CDLL(str(library))
        search = rules.wuziqi_search_scores
        search.argtypes = [
            c.c_char_p, c.c_size_t, c.POINTER(RulePath), c.POINTER(SearchScore),
            c.c_uint32, c.c_uint8, c.c_uint32, c.c_uint32,
        ]
        search.restype = c.c_bool
        model = ValueNetwork()
        with torch.no_grad():
            for weight in model.parameters():
                weight.zero_()
            model.output.bias.copy_(torch.tensor([1.25, -0.25, -1.0]))
        pt = BytesIO()
        torch.save(model.state_dict(), pt)
        data = pt.getvalue()
        path = RulePath(0, 2, (c.c_uint8 * CELL_COUNT)(84, 86))
        result = SearchScore()
        self.assertTrue(search(data, len(data), c.byref(path), c.byref(result), 1, 1, 1000, 1))
        win, _, loss = model.output.bias.softmax(0).detach().tolist()
        self.assertEqual((result.depth, result.score), (1, -round(50 * (win - loss))))
