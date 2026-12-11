from pathlib import Path
import unittest

from .rules import Rules, rules_library
from .strength import (
    DEFAULT_POSITIONS, UNKNOWN, Certificate, Proofs, compare_actions, load_positions, promotion,
    regret_bounds,
)


class StrengthTests(unittest.TestCase):
    def test_unresolved_action_keeps_regret_interval_and_cannot_pass_gate(self) -> None:
        win = Certificate(2, "verified_vct", 83)
        unknown = Certificate(None, "unresolved")
        self.assertEqual(regret_bounds(win.bounds(), UNKNOWN), (0.0, 1.0))
        self.assertEqual(compare_actions(83, 0, win, unknown), "unresolved")
        self.assertEqual(compare_actions(0, 0, unknown, unknown), "same_action")
        tactics = {"certified_optima": 1, "fixtures": [{
            "id": "fork", "root_proof": {"outcome": "win"}, "comparison": "unresolved",
        }]}
        self.assertEqual(promotion(0.61, 0.7, 0.5, tactics)["decision"], "inconclusive")
        tactics["fixtures"][0]["comparison"] = "regression"
        self.assertEqual(promotion(0.61, 0.7, 0.5, tactics)["decision"], "reject")
        tactics["fixtures"][0]["comparison"] = "no_regression"
        self.assertEqual(promotion(0.61, 0.7, 0.5, tactics)["decision"], "promote")

    def test_native_certificates_cover_win_draw_loss_and_opponent_reply(self) -> None:
        library = rules_library(Path(__file__).resolve().parent.parent / "target" / "release")
        if not library.is_file():
            self.skipTest("build the rules library with cargo build --release -p wuziqi-rules")
        cases = dict(load_positions(DEFAULT_POSITIONS))
        with Rules(library, 1) as rules:
            proofs = Proofs(rules, 100_000, 200_000)
            expected = {
                "first-player-win-now": 2, "second-player-win-now": 2, "center-multipart-threat": 2,
                "last-cell-draw": 1, "four-cells-forced-loss": 0, "no-proof-opening": None,
            }
            for name, score in expected.items():
                with self.subTest(name=name):
                    moves = cases[name]
                    position = proofs.position(moves)
                    self.assertEqual(position.outcome, "live")
                    self.assertEqual(proofs.prove(moves, position).score, score)
            moves = cases["must-answer-four"]
            root = proofs.prove(moves, proofs.position(moves))
            losing = proofs.action(moves, 5, root)
            self.assertEqual((losing.score, losing.method), (0, "verified_vct"))
