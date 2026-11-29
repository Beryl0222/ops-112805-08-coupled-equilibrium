"""临界限位：活动集合不唯一时的连通块屏蔽与前向凭据。"""

import json
import unittest
from pathlib import Path

import numpy as np

from eqlayer import CouplingSpec, EquilibriumLayer, layer_from_document

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class BoundaryCriticalTest(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.layer = layer_from_document(self.doc)
        self.lo = self.doc["lower"]
        self.up = self.doc["upper"]
        self.upstream = self.doc["upstream"]

    def test_ambiguous_component_is_forward_only(self):
        r = self.layer.train(
            self.doc["forces"]["boundary"], self.lo, self.up,
            upstream=self.upstream,
        )
        # 前向数值仍然有效……
        self.assertTrue(r.equilibrated)
        self.assertTrue(r.is_prediction_valid())
        np.testing.assert_allclose(r.x, [0.0, 0.0, 2.0, 2.0], atol=1e-12)
        # ……但训练资格被撤销，且原因显式给出。
        self.assertFalse(r.is_training_valid())
        self.assertTrue(r.forward_only)
        self.assertTrue(r.ambiguous[:2].all())
        # 节点 0、1 在同一耦合连通块内，必须整块屏蔽。
        self.assertTrue(r.blocked[:2].all())
        # 独立的节点 3 不受牵连。
        self.assertFalse(r.blocked[3])
        # 掩码保证被屏蔽位置的外力梯度不被静默使用。
        self.assertFalse(r.adjoint.grad_forces_mask[:2].any())
        self.assertTrue(r.adjoint.grad_forces_mask[3])
        # 接触屏蔽块的共享参数标记为不完整。
        self.assertFalse(r.adjoint.grad_parameters_valid["stiff"])
        self.assertFalse(r.adjoint.grad_parameters_valid["joint"])
        self.assertTrue(r.adjoint.grad_parameters_valid["free"])

    def test_revalidate_reacts_to_boundary_and_force_change(self):
        r = self.layer.train(
            self.doc["forces"]["release"], self.lo, self.up,
            upstream=self.upstream,
        )
        self.assertTrue(self.layer.revalidate(r)["training_valid"])

        # 界限改变：旧凭据的预测与训练资格同时失效。
        lo2 = [-0.5 if i == 0 else v for i, v in enumerate(self.lo)]
        other = self.layer.predict(self.doc["forces"]["release"], lo2, self.up)
        self.assertFalse(r.verify_input_unchanged(
            self.layer.coupling, other.f, other.lower, other.upper,
            self.layer.tolerances.kkt, self.layer.tolerances.boundary_tol,
            self.layer.tolerances.adjoint,
        ))

        # 外力改变同样失效，需要重新求解。
        f2 = [v + 0.2 for v in self.doc["forces"]["release"]]
        other2 = self.layer.predict(f2, self.lo, self.up)
        self.assertFalse(r.verify_input_unchanged(
            self.layer.coupling, other2.f, self.lo, self.up,
            self.layer.tolerances.kkt, self.layer.tolerances.boundary_tol,
            self.layer.tolerances.adjoint,
        ))

    def test_critical_component_isolated_from_trainable_island(self):
        # 4 节点链：节点 0 临界（贴下界、残差为 0）与内部节点 1 同块屏蔽；
        # 牢固夹紧的节点 2 把节点 3 隔成独立、仍可训练的自由块。
        entries = [[i, i, "d", 1.0] for i in range(4)]
        entries += [[i, i + 1, "o", 1.0] for i in range(3)]
        layer = EquilibriumLayer(
            CouplingSpec(entries, {"d": 3.0, "o": -1.0}, 4, 0.1),
            tolerances={"kkt": 1e-9, "boundary_tol": 1e-8,
                        "adjoint": 1e-10},
        )
        r = layer.train(
            [-0.5, 1.5, -3.0, 1.5], [0.0] * 4, [None] * 4,
            upstream=[1.0, 1.0, 1.0, 1.0],
        )
        self.assertTrue(r.equilibrated)
        np.testing.assert_allclose(r.x, [0.0, 0.5, 0.0, 0.5], atol=1e-8)
        self.assertTrue(r.ambiguous[0])
        self.assertFalse(r.ambiguous[2])
        self.assertTrue(r.blocked[0] and r.blocked[1])
        self.assertFalse(r.blocked[2] or r.blocked[3])
        self.assertFalse(r.adjoint.grad_forces_mask[0])
        self.assertTrue(r.adjoint.adjoint is not None)
        self.assertFalse(r.is_training_valid())
        # 独立自由块的外力伴随：3*lam3 = -1 -> grad_f3 = 1/3。
        self.assertAlmostEqual(r.adjoint.grad_forces[3], 1.0 / 3.0,
                               places=10)
        self.assertTrue(r.adjoint.grad_forces_mask[3])

    def test_predictor_can_reuse_forward_credential_after_revalidation(self):
        r = self.layer.predict(
            self.doc["forces"]["clamp"], self.lo, self.up)
        verdict = self.layer.revalidate(r)
        self.assertTrue(verdict["input_unchanged"])
        self.assertTrue(verdict["prediction_valid"])


if __name__ == "__main__":
    unittest.main()
