"""盒约束二次平衡层的隐式伴随。

对本次求解确认的自由（内部）集合 F，平衡条件为::

    H_FF x_F + H_FP x_P = f_F

给定上游向量 upstream（损失对 x 的导数），伴随方程::

    H_FF lambda_F = -upstream_F

于是::

    dL/df      = -lambda（自由位置），夹紧/固定位置为 0
    dL/dtheta_k = sum_edges w_k * (x_i lambda_j + x_j lambda_i - diag_k*...)

固定量不参与自身自由解，但其 x 仍通过 H_FP 进入其它变量的方程，
因此固定量上的耦合梯度天然包含在上述求和中。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import scipy.sparse.linalg as spla

from .coupling import Coupling


@dataclass(frozen=True)
class AdjointReport:
    ok: bool
    adjoint_residual: float
    grad_forces: np.ndarray            # 长度 n，被屏蔽位置为 0
    grad_forces_mask: np.ndarray       # True 表示该位置梯度可信
    grad_parameters: dict[str, float]
    grad_parameters_valid: dict[str, bool]
    adjoint: np.ndarray                # 长度 n，自由位置为 lambda，其余为 0


def _free_components(H: sp.csr_matrix, free: np.ndarray) -> list[np.ndarray]:
    """把自由位置按 H 的非零耦合切成连通块，逐块求解避免跨块污染。"""
    if not free.any():
        return []
    idx = np.flatnonzero(free)
    sub = (H[idx, :][:, idx]).tocsr()
    n_comp, labels = connected_components(sub, directed=False)
    return [idx[labels == c] for c in range(n_comp)]


def implicit_adjoint(
    coupling: Coupling,
    x: np.ndarray,
    f: np.ndarray,
    upstream: np.ndarray,
    free: np.ndarray,
    blocked: np.ndarray,
    adjoint_tol: float,
) -> AdjointReport:
    """按本次活动集合求对外力与共享耦合参数的伴随。

    ``blocked`` 为 True 的连通块不参与求解：对应输出位置清零并通过掩码告知
    调用方只能前向消费，绝不静默选用某一边的梯度。
    """
    n = coupling.n
    if upstream.shape != (n,):
        raise ValueError("upstream 长度与变量个数不一致")

    grad_f = np.zeros(n, dtype=np.float64)
    grad_f_mask = np.ones(n, dtype=bool)
    lam = np.zeros(n, dtype=np.float64)
    residual_norm = 0.0

    eligible = free & (~blocked)
    grad_f_mask[~eligible] = False

    H = coupling.H
    for nodes in _free_components(H, eligible):
        h_block = H[nodes, :][:, nodes].tocsr()
        lam_block = spla.spsolve(h_block, -upstream[nodes])
        lam[nodes] = lam_block
        block_res = float(np.max(np.abs(h_block @ lam_block + upstream[nodes])))
        residual_norm = max(residual_norm, block_res)

    grad_f[eligible] = -lam[eligible]
    ok = residual_norm <= adjoint_tol and np.all(np.isfinite(lam))

    # 逐共享参数聚合边贡献；碰到被屏蔽节点的边标记为不完整。
    grad_params: dict[str, float] = {}
    grad_valid: dict[str, bool] = {}
    for i, j, pid_name, w in coupling.entries:
        if i == j:
            contrib = w * x[i] * lam[i]
        else:
            contrib = w * (x[i] * lam[j] + x[j] * lam[i])
        grad_params[pid_name] = grad_params.get(pid_name, 0.0) + contrib
        edge_ok = (not blocked[i]) and (not blocked[j])
        grad_valid[pid_name] = grad_valid.get(pid_name, True) and edge_ok

    return AdjointReport(
        ok=ok,
        adjoint_residual=residual_norm,
        grad_forces=grad_f,
        grad_forces_mask=grad_f_mask,
        grad_parameters=grad_params,
        grad_parameters_valid=grad_valid,
        adjoint=lam,
    )
