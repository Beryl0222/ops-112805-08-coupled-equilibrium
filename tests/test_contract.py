"""输入契约、无效资料与有效但未达平衡的区分，以及资源限制。"""

import json
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from eqlayer import (
    ContractViolation,
    CouplingSpec,
    EquilibriumLayer,
    Limits,
    WorkspaceLimit,
    build_coupling,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.entries = self.doc["entries"]
        self.params = self.doc["parameters"]

    def test_gershgorin_weak_curvature_rejected(self):
        with self.assertRaises(ContractViolation):
            build_coupling(
                self.entries,
                {"stiff": 0.05, "joint": 0.5, "free": 2.0},
                4, 0.1,
            )

    def test_missing_diagonal_rejected(self):
        entries = [e for e in self.entries if not (e[0] == e[1] == 3)]
        with self.assertRaises(ContractViolation):
            build_coupling(entries, self.params, 4, 0.1)

    def test_index_out_of_bounds_rejected(self):
        entries = self.entries + [[2, 4, "free", 1.0]]
        with self.assertRaises(ContractViolation):
            build_coupling(entries, self.params, 4, 0.1)

    def test_duplicate_and_lower_triangle_rejected(self):
        with self.assertRaises(ContractViolation):
            build_coupling(
                self.entries + [[0, 1, "joint", -0.2]],
                self.params, 4, 0.1,
            )
        with self.assertRaises(ContractViolation):
            build_coupling(
                self.entries + [[1, 0, "joint", -0.2]],
                self.params, 4, 0.1,
            )

    def test_missing_parameter_rejected(self):
        with self.assertRaises(ContractViolation):
            build_coupling(
                self.entries, {"stiff": 3.0, "free": 2.0}, 4, 0.1)

    def test_invalid_item_distinguished_from_unconverged(self):
        layer = EquilibriumLayer(
            CouplingSpec(self.entries, self.params, 4, 0.1),
            tolerances=self.doc["tolerances"],
            limits=self.doc["limits"],
        )
        bad = layer.predict([np.nan, 1, 1, -2],
                            self.doc["lower"], self.doc["upper"])
        self.assertEqual(bad.status, "invalid_input")
        self.assertIsNotNone(bad.invalid_reason)
        self.assertFalse(bad.is_prediction_valid())

        tight = EquilibriumLayer(
            CouplingSpec(self.entries, self.params, 4, 0.1),
            tolerances=self.doc["tolerances"],
            limits=Limits(
                workspace_bytes=self.doc["limits"]["workspace_bytes"],
                chain_nodes=1,
            ),
        )
        stuck = tight.predict(
            self.doc["forces"]["release"],
            self.doc["lower"], self.doc["upper"],
        )
        self.assertEqual(stuck.status, "unconverged")
        self.assertIsNone(stuck.invalid_reason)
        self.assertFalse(stuck.is_prediction_valid())

    def test_batch_isolates_invalid_items(self):
        layer = EquilibriumLayer(
            CouplingSpec(self.entries, self.params, 4, 0.1),
            tolerances=self.doc["tolerances"],
            limits=self.doc["limits"],
        )
        results = layer.solve_batch([
            {"f": self.doc["forces"]["clamp"],
             "lower": self.doc["lower"], "upper": self.doc["upper"]},
            {"f": [1, 1],
             "lower": self.doc["lower"], "upper": self.doc["upper"]},
            {"f": self.doc["forces"]["release"],
             "lower": [5, 0, 2, None], "upper": self.doc["upper"]},
        ])
        self.assertEqual(
            [r.status for r in results],
            ["equilibrated", "invalid_input", "invalid_input"],
        )


class ResourceTest(unittest.TestCase):
    def test_workspace_budget_guards_retained_memory(self):
        doc = json.loads(SAMPLE.read_text(encoding="utf-8"))
        layer = EquilibriumLayer(
            CouplingSpec(doc["entries"], doc["parameters"], 4, 0.1),
            tolerances=doc["tolerances"],
            limits=Limits(workspace_bytes=4100, chain_nodes=6000),
        )
        with self.assertRaises(WorkspaceLimit):
            layer.predict(doc["forces"]["clamp"],
                          doc["lower"], doc["upper"])

    def test_large_sparse_problem_stays_sparse_and_in_chain_budget(self):
        rng = np.random.default_rng(7)
        n = 1500
        entries = [[i, i, "d", 1.0] for i in range(n)]
        entries += [[i, i + 1, "o", 1.0] for i in range(n - 1)]
        params = {"d": 4.0, "o": 1.0}
        layer = EquilibriumLayer(
            CouplingSpec(entries, params, n, 0.1),
            tolerances={"kkt": 1e-9, "boundary_tol": 1e-8,
                        "adjoint": 1e-10},
            limits=Limits(workspace_bytes=131072, chain_nodes=6000),
        )
        self.assertTrue(sp.issparse(layer.coupling.H))
        f = rng.normal(size=n)
        r = layer.train(
            f, [0.0] * n, [None] * n, upstream=rng.normal(size=n))
        self.assertEqual(r.status, "equilibrated")
        self.assertLessEqual(r.chain_used, 6000)
        self.assertTrue(r.adjoint.ok)
        # 新负荷快速再调用，暖启动不改变结果正确性。
        r2 = layer.predict(rng.normal(size=n), [0.0] * n, [None] * n)
        self.assertTrue(r2.equilibrated)


if __name__ == "__main__":
    unittest.main()
