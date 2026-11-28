"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        bounds = list(zip(d["lower"], d["upper"]))
        self.assertIn((2, 2), bounds)
        self.assertIn((None, None), bounds)
        self.assertEqual(d["forces"]["boundary"][:3], [0, 1, 1])
        self.assertEqual(sum(e[2] == "joint" for e in d["entries"]), 2)
