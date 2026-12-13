import ctypes as c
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
from .selfplay import forecast_losses, outcome_logit, save_round
from .value import ValueNetwork, load_value


class ValueCheckpointTests(unittest.TestCase):
    def test_both_value_heads_learn_white_defence_from_opponent_children(self) -> None:
        boards = torch.zeros(1, CELL_COUNT, dtype=torch.uint8)
        boards[0, :3] = torch.tensor([2, 1, 2])
        batch = [Sample((), 2, (), DRAW, 0.75, (3, 4, 0.2))]
        value = Mock(spec=Forecast)
        full = torch.zeros(3, 3, requires_grad=True)
        base = torch.zeros_like(full, requires_grad=True)
        value.joint.return_value = full, torch.zeros(3, CELL_COUNT), base
        _, loss = forecast_losses(value, boards, batch, torch.tensor([DRAW]))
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
