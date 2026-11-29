"""盒约束严格凸二次规划的 CPU 稀疏求解器。

求解::

    min 1/2 x^T H x - f^T x   s.t. lower <= x <= upper

其中 ``lower == upper`` 的位置为固定量：固定量可以把力传给其它变量，
但自身不参与自由解。

算法分两段，全程只访问稀疏矩阵向量积与稀疏主元分解，不构造稠密 Hessian，
也不保留任何迭代历史（只持有当前与上一个迭代点）：

1. 带回溯重启的投影 FISTA，快速进入正确活动面邻域；
2. 活动面 Newton 抛光：对当前自由面求解稀疏线性方程组，按乘子符号
   释放错误夹紧的位置；越面时回退到投影梯度再进入。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla

from .coupling import Coupling

# 投影梯度降到 kkt 容差的该倍数后，交给活动面 Newton 抛光。
_POLISH_TRIGGER = 100.0
# 每次越面回退使用的投影梯度步数。
_FALLBACK_SWEEPS = 20
# 活动面切换次数的安全余量（严格凸问题正常只需极少数切换）。
_SWITCH_MARGIN = 2


@dataclass(frozen=True)
class QpOutcome:
    x: np.ndarray
    chain_used: int
    fista_iterations: int
    face_switches: int
    converged: bool
    invalid_reason: str | None


def _project(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(y, lower), upper)


def _validate_inputs(
    coupling: Coupling,
    f: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    x0: np.ndarray | None,
) -> str | None:
    n = coupling.n
    if f.shape != (n,):
        return f"外力长度 {f.shape} 与变量个数 {n} 不一致"
    if lower.shape != (n,) or upper.shape != (n,):
        return "上下界长度与变量个数不一致"
    if not (np.all(np.isfinite(f))):
        return "外力必须全部为有限数"
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        return "边界只能是有限数或 ±inf（null），不能为 NaN"
    if np.any(lower > upper):
        return "存在 lower > upper 的不可行盒约束"
    if x0 is not None:
        if x0.shape != (n,):
            return "初值长度与变量个数不一致"
        if not np.all(np.isfinite(x0)):
            return "初值包含非有限数"
        if np.any((x0 < lower) | (x0 > upper)):
            return "初值不在盒约束内"
    return None


def solve_box_qp(
    coupling: Coupling,
    f: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    x0: np.ndarray | None,
    kkt_tol: float,
    boundary_tol: float,
    max_chain: int,
) -> QpOutcome:
    """求解单个盒约束 QP。

    ``max_chain`` 是本实例允许的矩阵向量积/稀疏求解总链节点数；
    用完仍未达到 ``kkt_tol`` 时 ``converged=False``，由调用方区分
    "有效但未达平衡"与无效资料。
    """
    f = np.asarray(f, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    reason = _validate_inputs(coupling, f, lower, upper, x0)
    if reason is not None:
        return QpOutcome(
            x=np.full(coupling.n, np.nan),
            chain_used=0,
            fista_iterations=0,
            face_switches=0,
            converged=False,
            invalid_reason=reason,
        )

    H = coupling.H
    n = coupling.n
    fixed = lower == upper
    # Lipschitz 常数上界：绝对值行和的最大值（Gershgorin 已保证正定性）。
    abs_h = H.copy()
    abs_h.data = np.abs(abs_h.data)
    lipschitz = float(np.asarray(abs_h.sum(axis=1)).max())
    if not math.isfinite(lipschitz) or lipschitz <= 0.0:
        lipschitz = float(np.max(H.diagonal()))

    if x0 is None:
        x = _project(np.zeros(n), lower, upper)
    else:
        x = np.array(x0, dtype=np.float64)
    x[fixed] = lower[fixed]

    chain = 0
    # ---------- 第一段：带重启的投影 FISTA ----------
    z = x.copy()
    momentum = 1.0
    fista_iters = 0
    polish_trigger = max(_POLISH_TRIGGER * kkt_tol, kkt_tol)
    pgn = np.inf
    # 暖启动若已落在抛光触发域内，零次 FISTA 直接进入活动面 Newton。
    if x0 is not None:
        grad0 = H @ x - f
        chain += 1
        pgn = lipschitz * float(
            np.max(np.abs(x - _project(x - grad0 / lipschitz,
                                       lower, upper)))
        )
    while chain < max_chain and pgn > polish_trigger:
        grad = H @ z - f
        chain += 1
        fista_iters += 1
        x_new = _project(z - grad / lipschitz, lower, upper)
        x_new[fixed] = lower[fixed]
        pgn = lipschitz * float(np.max(np.abs(z - x_new)))
        # 梯度重启：动量方向与新步方向成钝角时清零动量。
        if fista_iters >= 2 and np.dot(z - x_new, x_new - x) > 0.0:
            z = x_new.copy()
            momentum = 1.0
        else:
            t_new = (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum)) / 2.0
            z = x_new + ((momentum - 1.0) / t_new) * (x_new - x)
            z[fixed] = lower[fixed]
            momentum = t_new
        x = x_new
        if pgn <= polish_trigger:
            break

    # ---------- 第二段：活动面 Newton 抛光 ----------
    switches = 0
    converged = False
    while chain < max_chain:
        at_lower = (~fixed) & (np.abs(x - lower) <= boundary_tol)
        at_upper = (~fixed) & (np.abs(x - upper) <= boundary_tol)
        free = (~fixed) & (~at_lower) & (~at_upper)

        x_try = x.copy()
        if np.any(free):
            # 活动面求解时把被钉住的节点吸附到其声明界限的精确值，
            # 消除 FISTA 漂移对站立残差（尤其临界判定）的影响；
            # 若吸附到错误的面，下方乘子符号检验会释放该节点。
            pinned_value = np.where(at_upper, upper, lower)
            pinned_value[fixed] = lower[fixed]
            pinned = ~free
            xb = np.where(pinned, pinned_value, 0.0)
            rhs = f - H @ xb
            chain += 1
            h_ff = H[free, :][:, free].tocsr()
            d_free = spla.spsolve(h_ff, rhs[free])
            chain += 1
            x_try[free] = d_free
            x_try[pinned] = pinned_value[pinned]
            feasible = np.all(
                (x_try[free] >= lower[free] - boundary_tol)
                & (x_try[free] <= upper[free] + boundary_tol)
            )
        else:
            x_try = np.where(at_upper, upper, lower)
            x_try[fixed] = lower[fixed]
            feasible = True

        if not feasible:
            # 面 Newton 越面：回退若干投影梯度步后重新辨认活动面。
            switches += 1
            if switches > n + _SWITCH_MARGIN:
                break
            for _ in range(_FALLBACK_SWEEPS):
                if chain >= max_chain:
                    break
                grad = H @ x - f
                chain += 1
                x = _project(x - grad / lipschitz, lower, upper)
                x[fixed] = lower[fixed]
            continue

        x = x_try
        residual = H @ x - f
        chain += 1
        # 乘子符号检验：下界活动要求 r>=0，上界活动要求 r<=0。
        r_lower = np.where(at_lower, residual, np.inf)
        r_upper = np.where(at_upper, residual, -np.inf)
        worst_lower = int(np.argmin(r_lower))
        worst_upper = int(np.argmax(r_upper))
        release = None
        if at_lower.any() and r_lower[worst_lower] < -kkt_tol:
            release = worst_lower
        if at_upper.any() and r_upper[worst_upper] > kkt_tol:
            if release is None or r_upper[worst_upper] > -r_lower[worst_lower]:
                release = worst_upper
        if release is None:
            converged = True
            break
        switches += 1
        if switches > n + _SWITCH_MARGIN:
            break
        # 释放后下一轮重新辨面；释放点先投回盒内防止漂移。
        x[release] = _project(np.array([x[release]]),
                              np.array([lower[release]]),
                              np.array([upper[release]]))[0]

    return QpOutcome(
        x=x,
        chain_used=chain,
        fista_iterations=fista_iters,
        face_switches=switches,
        converged=converged,
        invalid_reason=None,
    )
