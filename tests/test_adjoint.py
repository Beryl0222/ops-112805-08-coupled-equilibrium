"""隐式伴随：有限差分与掩码语义。"""

import json
import unittest
from pathlib import Path

import numpy as np

from eqlayer import layer_from_document

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"
H_EPS = 1e-6


def load_doc():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


class AdjointTest(unittest.TestCase):
    def setUp(self):
        self.doc = load_doc()
        self.layer = layer_from_document(self.doc)
        self.lo = self.doc["lower"]
        self.up = self.doc["upper"]
        self.upstream = np.array(self.doc["upstream"], dtype=np.float64)

    def _loss(self, doc, forces):
        layer = layer_from_document(doc)
        r = layer.predict(forces, doc["lower"], doc["upper"])
        assert r.equilibrated
        return float(self.upstream @ r.x)

    def test_force_adjoint_matches_finite_difference(self):
        f = np.array(self.doc["forces"]["release"], dtype=np.float64)
        r = self.layer.train(f, self.lo, self.up, upstream=self.upstream)
        self.assertTrue(r.is_training_valid())
        base = self._loss(self.doc, f)
        fd = np.zeros_like(f)
        for k in range(len(f)):
            fp = f.copy()
            fp[k] += H_EPS
            fd[k] = (self._loss(self.doc, fp) - base) / H_EPS
        np.testing.assert_allclose(r.adjoint.grad_forces, fd, atol=1e-5)
        # 固定/夹紧位置不提供外力梯度，并通过掩码明示。
        self.assertFalse(r.adjoint.grad_forces_mask[2])
        self.assertTrue(r.adjoint.grad_forces_mask[0])
        self.assertEqual(r.adjoint.grad_forces[2], 0.0)

    def test_parameter_adjoint_matches_finite_difference(self):
        f = np.array(self.doc["forces"]["release"], dtype=np.float64)
        r = self.layer.train(f, self.lo, self.up, upstream=self.upstream)
        base = self._loss(self.doc, f)
        for key, analytic in r.adjoint.grad_parameters.items():
            doc2 = json.loads(json.dumps(self.doc))
            doc2["parameters"][key] += H_EPS
            fd = (self._loss(doc2, f) - base) / H_EPS
            self.assertAlmostEqual(analytic, fd, delta=1e-5)
            self.assertTrue(r.adjoint.grad_parameters_valid[key])

    def test_fixed_node_still_contributes_coupling_gradient(self):
        # 夹紧工况：节点 3 自由，free 参数的对角梯度应来自固定量之外的耦合，
        # 且解析梯度与有限差分一致（固定量把力传给了其它变量）。
        f = np.array(self.doc["forces"]["clamp"], dtype=np.float64)
        r = self.layer.train(f, self.lo, self.up, upstream=self.upstream)
        base = self._loss(self.doc, f)
        doc2 = json.loads(json.dumps(self.doc))
        doc2["parameters"]["free"] += H_EPS
        fd = (self._loss(doc2, f) - base) / H_EPS
        self.assertAlmostEqual(
            r.adjoint.grad_parameters["free"], fd, delta=1e-5)
        self.assertEqual(r.adjoint.adjoint_residual, 0.0)

    def test_adjoint_residual_within_adjoint_tolerance(self):
        f = np.array(self.doc["forces"]["release"], dtype=np.float64)
        r = self.layer.train(f, self.lo, self.up, upstream=self.upstream)
        self.assertLessEqual(
            r.adjoint.adjoint_residual, self.doc["tolerances"]["adjoint"] + 1e-15)


if __name__ == "__main__":
    unittest.main()
