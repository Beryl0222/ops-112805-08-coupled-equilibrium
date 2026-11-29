"""参考资料 cases.json 上的端到端行为。"""

import json
import unittest
from pathlib import Path

import numpy as np

from eqlayer import (
    CLAMP_LOWER,
    CLAMP_UPPER,
    FIXED,
    FREE,
    CouplingSpec,
    EquilibriumLayer,
    layer_from_document,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


def load_doc():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


class ReferenceCasesTest(unittest.TestCase):
    def setUp(self):
        self.doc = load_doc()
        self.layer = layer_from_document(self.doc)
        self.lo = self.doc["lower"]
        self.up = self.doc["upper"]

    def test_clamp_case_actual_directions(self):
        r = self.layer.predict(
            self.doc["forces"]["clamp"], self.lo, self.up,
            x0=self.doc["seeds"]["cold"],
        )
        self.assertEqual(r.status, "equilibrated")
        np.testing.assert_allclose(r.x, [1.0, 0.0, 2.0, 2.0], atol=1e-12)
        self.assertEqual(
            r.directions.tolist(),
            [CLAMP_UPPER, CLAMP_LOWER, FIXED, FREE],
        )
        self.assertLessEqual(r.feasibility_residual, self.doc["tolerances"]["kkt"])
        self.assertLessEqual(r.stationarity_residual, self.doc["tolerances"]["kkt"])
        self.assertLessEqual(
            r.complementarity_residual, self.doc["tolerances"]["kkt"])
        self.assertTrue(r.is_prediction_valid())
        self.assertTrue(r.is_training_valid())

    def test_release_case_warm_start_does_not_pin_old_activity(self):
        # 先在 clamp 上把节点 0 卡在上界，再换 release 外力。
        warm = self.layer.predict(
            self.doc["forces"]["clamp"], self.lo, self.up,
            x0=self.doc["seeds"]["last"],
        )
        self.assertTrue(warm.equilibrated)
        cold = self.layer.predict(
            self.doc["forces"]["release"], self.lo, self.up)
        again = self.layer.predict(
            self.doc["forces"]["release"], self.lo, self.up)
        self.assertEqual(again.status, "equilibrated")
        np.testing.assert_allclose(again.x, cold.x, atol=1e-12)
        # 节点 0 必须被释放为内部自由变量。
        self.assertEqual(again.directions[0], FREE)
        self.assertGreater(again.x[0], 0.0)
        self.assertLess(again.x[0], 1.0)
        # 固定量保持固定，且参与了耦合。
        self.assertEqual(again.directions[2], FIXED)
        self.assertEqual(again.x[2], 2.0)

    def test_explicit_stale_x0_is_only_a_numeric_hint(self):
        # 调用方显式给了停在上一实例夹紧面上的初值。
        r = self.layer.predict(
            self.doc["forces"]["release"], self.lo, self.up,
            x0=self.doc["seeds"]["last"],
        )
        self.assertEqual(r.status, "equilibrated")
        np.testing.assert_allclose(
            r.x, [12 / 35, 2 / 35, 2.0, -1.0], atol=1e-10)

    def test_unbounded_sides_accepted(self):
        # 节点 3 两侧均为 null：必须按无界变量求解。
        r = self.layer.predict(
            self.doc["forces"]["release"], self.lo, self.up)
        self.assertEqual(r.x[3], -1.0)
        self.assertEqual(r.directions[3], FREE)

    def test_wrong_face_start_is_released_not_trusted(self):
        # 6 节点双侧界链：从全部压在下界的错误活动面出发，
        # 求解器必须自行释放并得到与无偏起点一致的解。
        entries = [[i, i, "d", 1.0] for i in range(6)]
        entries += [[i, i + 1, "o", 1.0] for i in range(5)]
        layer = EquilibriumLayer(
            CouplingSpec(entries, {"d": 3.0, "o": -1.0}, 6, 0.1),
            tolerances={"kkt": 1e-10, "boundary_tol": 1e-9,
                        "adjoint": 1e-11},
        )
        f = [5.0, -4.0, 0.3, -0.3, 4.0, -5.0]
        lo, up = [0.0] * 6, [1.0] * 6
        ref = layer.predict(f, lo, up)
        self.assertEqual(ref.status, "equilibrated")
        from_wrong_face = layer.predict(f, lo, up, x0=[0.0] * 6)
        np.testing.assert_allclose(from_wrong_face.x, ref.x, atol=1e-11)
        # 独立核验每个位置的夹紧方向与乘子符号一致。
        resid = layer.coupling.H @ ref.x - np.asarray(f)
        for i in range(6):
            if ref.directions[i] == CLAMP_LOWER:
                self.assertGreaterEqual(resid[i], -1e-10)
            elif ref.directions[i] == CLAMP_UPPER:
                self.assertLessEqual(resid[i], 1e-10)
            else:
                self.assertLessEqual(abs(resid[i]), 1e-10)


if __name__ == "__main__":
    unittest.main()
