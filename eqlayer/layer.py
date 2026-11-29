"""可直接调用的盒约束二次平衡层。

典型用法::

    from eqlayer import EquilibriumLayer, CouplingSpec

    layer = EquilibriumLayer(CouplingSpec(entries, parameters, n, min_curvature),
                             tolerances=dict(kkt=1e-9, boundary_tol=1e-8,
                                             adjoint=1e-10))
    result = layer.predict(f, lower, upper)          # 新负荷自动暖启动
    result = layer.train(f, lower, upper, upstream)  # 平衡后求伴随

设计约束（对应交换资料中的 limits）：

* 不形成稠密 Hessian：所有运算基于 CSR 稀疏矩阵；
* 不持续保留迭代历史：求解器只持有当前/上一迭代点，结果只返回最终解与凭据；
* ``chain_nodes`` 限制单项稀疏矩阵向量积/求解次数；
* ``workspace_bytes`` 限制调用间持续保留的工作内存（仅含暖启动缓存，
  不含调用方持有的输入与输出；详见构造参数文档）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from .adjoint import AdjointReport, implicit_adjoint
from .bounds import parse_bounds
from .coupling import Coupling, build_coupling
from .credential import Credential, EquilibriumResult, _fingerprint
from .errors import WorkspaceLimit
from .qp import solve_box_qp
from .verify import FIXED, verify_kkt

# 保留数组的每个元素按 float64 计；凭据等 Python 对象的常数开销单独计入。
_DTYPE_BYTES = np.dtype(np.float64).itemsize
_PYTHON_OVERHEAD = 4096


@dataclass(frozen=True)
class Tolerances:
    kkt: float = 1e-9
    boundary_tol: float = 1e-8
    adjoint: float = 1e-10


@dataclass(frozen=True)
class Limits:
    workspace_bytes: int = 131072
    chain_nodes: int = 6000


@dataclass(frozen=True)
class CouplingSpec:
    """构造耦合所需的资料。"""

    entries: Sequence[Sequence[object]]
    parameters: Mapping[str, float]
    n: int
    min_curvature: float


@dataclass
class _WarmCache:
    bounds_token: tuple
    x: np.ndarray


class EquilibriumLayer:
    """CPU 上的学习型盒约束二次平衡层。"""

    def __init__(
        self,
        spec: CouplingSpec,
        tolerances: Mapping[str, float] | Tolerances | None = None,
        limits: Mapping[str, int] | Limits | None = None,
    ) -> None:
        if isinstance(tolerances, Tolerances):
            self.tolerances = tolerances
        else:
            tolerances = tolerances or {}
            self.tolerances = Tolerances(
                kkt=float(tolerances.get("kkt", 1e-9)),
                boundary_tol=float(tolerances.get("boundary_tol", 1e-8)),
                adjoint=float(tolerances.get("adjoint", 1e-10)),
            )
        if isinstance(limits, Limits):
            self.limits = limits
        else:
            limits = limits or {}
            self.limits = Limits(
                workspace_bytes=int(limits.get("workspace_bytes", 131072)),
                chain_nodes=int(limits.get("chain_nodes", 6000)),
            )
        self.coupling: Coupling = build_coupling(
            spec.entries, spec.parameters, spec.n, spec.min_curvature
        )
        self._cache: _WarmCache | None = None
        self._check_workspace(np.zeros(0, dtype=np.float64))

    # ------------------------------------------------------------------
    # 工作区预算
    # ------------------------------------------------------------------
    def _retained_bytes(self, candidate: np.ndarray | None) -> int:
        total = _PYTHON_OVERHEAD
        if self._cache is not None:
            total += self._cache.x.size * _DTYPE_BYTES
        if candidate is not None:
            total += candidate.size * _DTYPE_BYTES
        return total

    def _check_workspace(self, candidate: np.ndarray | None) -> None:
        used = self._retained_bytes(candidate)
        if used > self.limits.workspace_bytes:
            raise WorkspaceLimit(
                f"持续保留工作内存 {used} B 超出 workspace_bytes="
                f"{self.limits.workspace_bytes} B（暖启动缓存预算不足，"
                "可调高 limits.workspace_bytes 或改用显式 x0 调用）"
            )

    # ------------------------------------------------------------------
    # 单项输入整理
    # ------------------------------------------------------------------
    def _prepare(
        self,
        f: Sequence[float],
        lower: Sequence[float | None],
        upper: Sequence[float | None],
        x0: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, str | None]:
        n = self.coupling.n
        f_arr = np.asarray(f, dtype=np.float64)
        lo, up = parse_bounds(lower, upper)
        if f_arr.shape != (n,) or lo.shape != (n,) or up.shape != (n,):
            return f_arr, lo, up, x0, "输入长度与变量个数不一致"
        if not np.all(np.isfinite(f_arr)):
            return f_arr, lo, up, x0, "外力必须全部为有限数"
        if np.any(np.isnan(lo)) or np.any(np.isnan(up)):
            return f_arr, lo, up, x0, "边界只能是有限数或 ±inf（null），不能为 NaN"
        if np.any(lo > up):
            return f_arr, lo, up, x0, "存在 lower > upper 的不可行盒约束"
        if x0 is not None:
            x0 = np.asarray(x0, dtype=np.float64)
            if x0.shape != (n,) or not np.all(np.isfinite(x0)):
                return f_arr, lo, up, None, "初值长度不符或含非有限数"
            if np.any((x0 < lo) | (x0 > up)):
                return f_arr, lo, up, None, "初值不在盒约束内"
        return f_arr, lo, up, x0, None

    # ------------------------------------------------------------------
    # 求解
    # ------------------------------------------------------------------
    def solve(
        self,
        f: Sequence[float],
        lower: Sequence[float | None],
        upper: Sequence[float | None],
        x0: Sequence[float] | None = None,
        upstream: Sequence[float] | None = None,
    ) -> EquilibriumResult:
        """求解单个实例；``upstream`` 给定时同时计算隐式伴随。"""
        tol = self.tolerances
        f_arr, lo, up, x_start, bad = self._prepare(f, lower, upper, None)
        if bad is not None:
            return self._invalid_result(f_arr, lo, up, bad, upstream)

        if x0 is not None:
            x_start = np.asarray(x0, dtype=np.float64)
            if x_start.shape != (self.coupling.n,) or not np.all(
                np.isfinite(x_start)
            ) or np.any((x_start < lo) | (x_start > up)):
                # 不可用初值只是数值建议，丢弃后冷启动，不改变实例有效性。
                x_start = None
        elif self._cache is not None and self._cache.bounds_token == (
            lo.tobytes(), up.tobytes()
        ):
            # 仅当界限与上次完全一致才复用暖启动；上一实例的活动方向不参与判断。
            x_start = self._cache.x.copy()

        outcome = solve_box_qp(
            self.coupling, f_arr, lo, up, x_start,
            kkt_tol=tol.kkt,
            boundary_tol=tol.boundary_tol,
            max_chain=self.limits.chain_nodes,
        )
        if outcome.invalid_reason is not None:
            return self._invalid_result(
                f_arr, lo, up, outcome.invalid_reason, upstream
            )

        report = verify_kkt(
            self.coupling, f_arr, lo, up, outcome.x,
            kkt_tol=tol.kkt, boundary_tol=tol.boundary_tol,
        )
        status = "equilibrated" if report.equilibrated else "unconverged"

        adjoint_report: AdjointReport | None = None
        forward_only_reasons: list[str] = []
        training_eligible = report.equilibrated
        if report.ambiguous.any():
            forward_only_reasons.append(
                "boundary_critical: 活动集合不唯一，受影响连通块只可前向消费"
            )
            training_eligible = False

        if upstream is not None and report.equilibrated:
            free_mask = report.directions == np.int8(0)
            adjoint_report = implicit_adjoint(
                self.coupling, outcome.x, f_arr,
                np.asarray(upstream, dtype=np.float64),
                free=free_mask,
                blocked=report.blocked,
                adjoint_tol=tol.adjoint,
            )
            if not adjoint_report.ok:
                training_eligible = False
                forward_only_reasons.append(
                    f"adjoint_residual {adjoint_report.adjoint_residual:.3g} "
                    f"超过 adjoint 容差 {tol.adjoint:.3g}"
                )
        elif upstream is not None:
            training_eligible = False
            forward_only_reasons.append("未达平衡，伴随未计算")

        credential = Credential(
            fingerprint=_fingerprint(
                self.coupling, f_arr, lo, up,
                tol.kkt, tol.boundary_tol, tol.adjoint,
            ),
            equilibrated=report.equilibrated,
            training_eligible=training_eligible,
            forward_only_reasons=tuple(forward_only_reasons),
            adjoint_residual=(
                None if adjoint_report is None
                else adjoint_report.adjoint_residual
            ),
        )
        result = EquilibriumResult(
            x=outcome.x,
            f=f_arr,
            lower=lo,
            upper=up,
            status=status,
            directions=report.directions,
            feasibility_residual=report.feasibility_residual,
            stationarity_residual=report.stationarity_residual,
            complementarity_residual=report.complementarity_residual,
            ambiguous=report.ambiguous,
            blocked=report.blocked,
            blocked_components=report.blocked_components,
            chain_used=outcome.chain_used,
            face_switches=outcome.face_switches,
            fista_iterations=outcome.fista_iterations,
            invalid_reason=None,
            credential=credential,
            adjoint=adjoint_report,
        )

        if report.equilibrated:
            # 只缓存平衡解，且在持续内存预算内；界限变化时旧缓存自然不再命中。
            self._check_workspace(outcome.x)
            self._cache = _WarmCache(
                bounds_token=(lo.tobytes(), up.tobytes()), x=outcome.x.copy()
            )
        return result

    def predict(
        self,
        f: Sequence[float],
        lower: Sequence[float | None],
        upper: Sequence[float | None],
        x0: Sequence[float] | None = None,
    ) -> EquilibriumResult:
        """预测入口：新负荷下自动使用上次平衡解作为数值建议。"""
        return self.solve(f, lower, upper, x0=x0, upstream=None)

    def train(
        self,
        f: Sequence[float],
        lower: Sequence[float | None],
        upper: Sequence[float | None],
        upstream: Sequence[float],
        x0: Sequence[float] | None = None,
    ) -> EquilibriumResult:
        """训练入口：达到平衡后按本次活动集合计算隐式伴随与凭据。"""
        return self.solve(f, lower, upper, x0=x0, upstream=upstream)

    def solve_batch(
        self, items: Iterable[Mapping[str, object]]
    ) -> list[EquilibriumResult]:
        """批量求解。每项为含 f/lower/upper（可选 x0、upstream）的映射。

        单项数据问题不会中断整批，对应结果 ``status="invalid_input"``；
        共享耦合的契约问题在构造层时即抛出 :class:`ContractViolation`。
        """
        results: list[EquilibriumResult] = []
        for item in items:
            results.append(
                self.solve(
                    f=item["f"],
                    lower=item["lower"],
                    upper=item["upper"],
                    x0=item.get("x0"),
                    upstream=item.get("upstream"),
                )
            )
        return results

    def revalidate(self, result: EquilibriumResult) -> dict[str, bool]:
        """用当前层的耦合与结果自带输入复验两类有效性。

        界限或耦合参数改变后，旧指纹对不上，两类有效性同时失效；
        外力改变时同样需要重新求解。
        """
        unchanged = result.verify_input_unchanged(
            self.coupling, result.f, result.lower, result.upper,
            self.tolerances.kkt, self.tolerances.boundary_tol,
            self.tolerances.adjoint,
        )
        return {
            "input_unchanged": unchanged,
            "prediction_valid": unchanged and result.is_prediction_valid(),
            "training_valid": unchanged and result.is_training_valid(),
        }

    # ------------------------------------------------------------------
    def _invalid_result(
        self,
        f: np.ndarray,
        lo: np.ndarray,
        up: np.ndarray,
        reason: str,
        upstream: Sequence[float] | None,
    ) -> EquilibriumResult:
        n = self.coupling.n
        credential = Credential(
            fingerprint="",
            equilibrated=False,
            training_eligible=False,
            forward_only_reasons=(f"invalid_input: {reason}",),
            adjoint_residual=None,
        )
        return EquilibriumResult(
            x=np.full(n, np.nan),
            f=f,
            lower=lo,
            upper=up,
            status="invalid_input",
            directions=np.full(n, FIXED, dtype=np.int8),
            feasibility_residual=np.inf,
            stationarity_residual=np.inf,
            complementarity_residual=np.inf,
            ambiguous=np.zeros(n, dtype=bool),
            blocked=np.ones(n, dtype=bool),
            blocked_components=np.asarray([], dtype=np.int32),
            chain_used=0,
            face_switches=0,
            fista_iterations=0,
            invalid_reason=reason,
            credential=credential,
            adjoint=None,
        )
