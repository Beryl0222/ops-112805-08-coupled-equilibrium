"""前向凭据：让后续预测与训练调用可以复验界限/负荷是否改变。

凭据只保存输入指纹与验证结论，不保存迭代历史。指纹覆盖耦合（含参数）、
外力、上下界与容差；上下界变化与外力变化都立即使旧凭据失效。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .coupling import Coupling


def _fingerprint(
    coupling: Coupling,
    f: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    kkt_tol: float,
    boundary_tol: float,
    adjoint_tol: float,
) -> str:
    # 兼容 JSON 风格的 None 边界，统一折算成 ±inf 再入指纹。
    lo = np.asarray(lower, dtype=np.float64)
    up = np.asarray(upper, dtype=np.float64)
    payload = {
        "coupling": coupling.token,
        "f": [float(v) for v in np.asarray(f, dtype=np.float64)],
        "lower": [None if not np.isfinite(v) else float(v) for v in lo],
        "upper": [None if not np.isfinite(v) else float(v) for v in up],
        "kkt": float(kkt_tol),
        "boundary": float(boundary_tol),
        "adjoint": float(adjoint_tol),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class Credential:
    """一次求解的可复验凭据。

    Attributes:
        fingerprint: 输入指纹。
        equilibrated: 是否在 kkt 容差内通过可行性、站立性、互补性验证。
        training_eligible: 是否可用于训练伴随（平衡、伴随达标、无屏蔽连通块）。
        forward_only_reasons: 只可前向消费的原因列表（如临界限位屏蔽）。
        adjoint_residual: 伴随方程最大残差（未计算时为 None）。
    """

    fingerprint: str
    equilibrated: bool
    training_eligible: bool
    forward_only_reasons: tuple[str, ...]
    adjoint_residual: float | None

    def matches(
        self,
        coupling: Coupling,
        f: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        kkt_tol: float,
        boundary_tol: float,
        adjoint_tol: float,
    ) -> bool:
        """当前输入与颁发凭据时的输入是否逐位一致（界限改变即失效）。"""
        return self.fingerprint == _fingerprint(
            coupling, f, lower, upper, kkt_tol, boundary_tol, adjoint_tol
        )

    def prediction_valid(self) -> bool:
        """预测数值是否有效：只需通过平衡验证。"""
        return self.equilibrated

    def training_valid(self) -> bool:
        """训练资格是否有效：平衡且伴随可信且无临界屏蔽。"""
        return self.training_eligible


@dataclass
class EquilibriumResult:
    """单项求解的完整结果。"""

    x: np.ndarray
    f: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    status: str                      # equilibrated / unconverged / invalid_input
    directions: np.ndarray           # int8 实际夹紧方向
    feasibility_residual: float
    stationarity_residual: float
    complementarity_residual: float
    ambiguous: np.ndarray
    blocked: np.ndarray
    blocked_components: np.ndarray
    chain_used: int
    face_switches: int
    fista_iterations: int
    invalid_reason: str | None
    credential: Credential
    adjoint: "object | None" = field(default=None)  # AdjointReport 或 None

    @property
    def equilibrated(self) -> bool:
        return self.status == "equilibrated"

    @property
    def forward_only(self) -> bool:
        return bool(self.credential.forward_only_reasons)

    def is_prediction_valid(self) -> bool:
        return self.credential.prediction_valid()

    def is_training_valid(self) -> bool:
        return self.credential.training_valid()

    def verify_input_unchanged(
        self,
        coupling: Coupling,
        f: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        kkt_tol: float,
        boundary_tol: float,
        adjoint_tol: float,
    ) -> bool:
        """复验当前输入是否与本结果颁发时一致。"""
        return self.credential.matches(
            coupling, f, lower, upper, kkt_tol, boundary_tol, adjoint_tol
        )
