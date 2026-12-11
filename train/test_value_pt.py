import ctypes as c
from io import BytesIO
from pathlib import Path
import unittest

import torch

from .rules import CELL_COUNT, RulePath, rules_library
from .value import MotifValueNetwork


class ValueCheckpointTests(unittest.TestCase):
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
        model = MotifValueNetwork()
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
