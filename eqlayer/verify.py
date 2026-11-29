"""KKT 验证、实际夹紧方向与临界限位的梯度资格判定。

活动方向按解、站立残差 ``r = Hx - f`` 与 ``boundary_tol`` 同时判定。
当某个限位临界位置在容差内同时满足"边界活动"与"内部自由"两种判定时，
活动集合不唯一，整个受影响的耦合连通块都不提供训练梯度，只可前向消费。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .coupling import Coupling

# 方向编码：下界夹紧 / 内部自由 / 上界夹紧 / 固定量。
CLAMP_LOWER = np.int8(-1)
FREE = np.int8(0)
CLAMP_UPPER = np.int8(1)
FIXED = np.int8(2)


@dataclass(frozen=True)
class KktReport:
    equilibrated: bool
    directions: np.ndarray          # int8，长度 n
    feasibility_residual: float     # 最大盒约束违反
    stationarity_residual: float    # 自由面最大 |Hx - f|
    complementarity_residual: float
    ambiguous: np.ndarray           # bool：活动集合不唯一的临界位置
    blocked: np.ndarray             # bool：不提供训练梯度的连通块
    blocked_components: np.ndarray  # 被屏蔽的连通块编号（自由面编号）
    residual: np.ndarray            # r = Hx - f
    at_lower: np.ndarray
    at_upper: np.ndarray


def verify_kkt(
    coupling: Coupling,
    f: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    x: np.ndarray,
    kkt_tol: float,
    boundary_tol: float,
) -> KktReport:
    """对给定解做独立 KKT 验证，不依赖求解器内部状态。"""
    H = coupling.H
    n = coupling.n
    fixed = lower == upper

    feasibility = np.maximum(0.0, np.maximum(lower - x, x - upper))
    feasibility_res = float(np.max(feasibility)) if n else 0.0

    residual = H @ x - f
    at_lower = (~fixed) & (np.abs(x - lower) <= boundary_tol)
    at_upper = (~fixed) & (np.abs(x - upper) <= boundary_tol)

    interior = ~(fixed | at_lower | at_upper)
    stationarity = np.abs(np.where(interior, residual, 0.0))
    stationarity_res = float(np.max(stationarity)) if interior.any() else 0.0

    # 互补条件（自然残差形式），无限侧用 0 松弛参与，避免 inf*0 的 NaN：
    #   (x-lower)_i * r_i = 0,  (upper-x)_i * (-r_i) = 0
    slack_lower = np.where(np.isneginf(lower), 0.0,
                           np.maximum(x - lower, 0.0))
    slack_upper = np.where(np.isposinf(upper), 0.0,
                           np.maximum(upper - x, 0.0))
    comp_lower = slack_lower * np.maximum(residual, 0.0)
    comp_upper = slack_upper * np.maximum(-residual, 0.0)
    complementarity_res = float(
        max(np.max(comp_lower), np.max(comp_upper), 0.0)
    )

    equilibrated = (
        feasibility_res <= kkt_tol
        and stationarity_res <= kkt_tol
        and complementarity_res <= kkt_tol
    )

    # 临界判定：贴界且站立残差在 kkt 容差内 -> 边界/内部两种身份同时成立。
    ambiguous = (at_lower | at_upper) & (np.abs(residual) <= kkt_tol)

    directions = np.empty(n, dtype=np.int8)
    directions[fixed] = FIXED
    directions[at_upper & ~fixed] = CLAMP_UPPER
    directions[at_lower & ~fixed] = CLAMP_LOWER
    directions[interior] = FREE

    # 在"非固定 + 非确定活动"图上求连通块；含 ambiguous 的块整体屏蔽。
    uncertain = ~(fixed | (at_lower & ~ambiguous) | (at_upper & ~ambiguous))
    blocked, blocked_components = _blocked_components(H, uncertain, ambiguous)

    return KktReport(
        equilibrated=equilibrated,
        directions=directions,
        feasibility_residual=feasibility_res,
        stationarity_residual=stationarity_res,
        complementarity_residual=complementarity_res,
        ambiguous=ambiguous,
        blocked=blocked,
        blocked_components=blocked_components,
        residual=residual,
        at_lower=at_lower,
        at_upper=at_upper,
    )


def _blocked_components(
    H: sp.csr_matrix, uncertain: np.ndarray, ambiguous: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = H.shape[0]
    blocked = np.zeros(n, dtype=bool)
    if not uncertain.any():
        return blocked, np.asarray([], dtype=np.int32)

    idx = np.flatnonzero(uncertain)
    sub = (H[idx, :][:, idx]).tocsr()
    sub.setdiag(0.0)
    sub.eliminate_zeros()
    n_comp, labels = connected_components(sub, directed=False)
    dirty = np.unique(labels[ambiguous[idx]]) if ambiguous.any() else np.asarray([])
    for lab in dirty:
        blocked[idx[labels == lab]] = True
    return blocked, dirty.astype(np.int32)
