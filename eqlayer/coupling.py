"""稀疏对称耦合的构造、强凸契约与稳定令牌。

耦合以镜像上三角条目登记：``[i, j, 参数 ID, 权重]``，实际矩阵元素为
``权重 * 参数[参数ID]``。矩阵始终以 CSR 稀疏格式保存，任何求解路径都不会
物化为稠密数组。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from .errors import ContractViolation


def _stable_token(payload: object) -> str:
    """对可 JSON 化资料计算确定性令牌（排序键、无空白分隔）。"""
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class Coupling:
    """稀疏对称耦合矩阵及其强凸契约信息。

    Attributes:
        H: CSR 对称矩阵，Gershgorin 下界不低于 ``min_curvature``。
        n: 变量个数。
        parameter_ids: 每条登记条目对应的参数 ID（与上三角条目等长）。
        weights: 每条登记条目的权重。
        entries: 规范化后的 ``(i, j, 参数ID, 权重)`` 上三角条目。
        min_curvature: 契约要求的 Gershgorin 下界阈值。
        gershgorin: 实际 Gershgorin 行下界数组。
        token: 覆盖结构、参数与阈值的确定性令牌。
    """

    H: sp.csr_matrix
    n: int
    parameter_ids: tuple[str, ...]
    weights: np.ndarray
    entries: tuple[tuple[int, int, str, float], ...]
    min_curvature: float
    gershgorin: np.ndarray
    token: str

    @property
    def parameters(self) -> tuple[str, ...]:
        """按首次出现顺序排列的全部共享参数 ID。"""
        seen: dict[str, None] = {}
        for pid in self.parameter_ids:
            seen.setdefault(pid, None)
        return tuple(seen)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        return self.H @ x


def build_coupling(
    entries: Sequence[Sequence[object]],
    parameters: Mapping[str, float],
    n: int,
    min_curvature: float,
) -> Coupling:
    """按交换约定构造耦合并校验强凸输入契约。

    Args:
        entries: ``[i, j, 参数 ID, 权重]`` 序列，只接受上三角（含对角）。
        parameters: 参数 ID 到数值的映射，参数必须为有限数。
        n: 变量个数。
        min_curvature: Gershgorin 严格正定下界阈值。

    Raises:
        ContractViolation: 索引越界、重复/缺对角、参数缺失或曲率不达标。
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ContractViolation("变量个数 n 必须为正整数")
    if not np.isfinite(min_curvature) or min_curvature <= 0:
        raise ContractViolation("min_curvature 必须为正有限数")

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    norm_entries: list[tuple[int, int, str, float]] = []
    pids: list[str] = []
    weights: list[float] = []
    seen_pairs: set[tuple[int, int]] = set()
    diag_seen: set[int] = set()

    for raw in entries:
        if len(raw) != 4:
            raise ContractViolation(f"条目长度必须为 4：{raw!r}")
        i, j, pid, w = raw
        if not isinstance(i, (int, np.integer)) or not isinstance(
            j, (int, np.integer)
        ):
            raise ContractViolation(f"条目索引必须为整数：{raw!r}")
        i, j = int(i), int(j)
        if not (0 <= i < n and 0 <= j < n):
            raise ContractViolation(f"条目索引越界：{raw!r}")
        if i > j:
            raise ContractViolation(f"只接受镜像上三角条目 (i<=j)：{raw!r}")
        if (i, j) in seen_pairs:
            raise ContractViolation(f"重复登记的矩阵位置：({i}, {j})")
        seen_pairs.add((i, j))
        if i == j:
            diag_seen.add(i)
        if not isinstance(pid, str):
            raise ContractViolation(f"参数 ID 必须为字符串：{raw!r}")
        if pid not in parameters:
            raise ContractViolation(f"参数 {pid!r} 未提供数值")
        w = float(w)
        value = w * float(parameters[pid])
        if not np.isfinite(value):
            raise ContractViolation(f"条目系数不是有限数：{raw!r}")

        rows.append(i)
        cols.append(j)
        vals.append(value)
        if i != j:
            # 镜像登记，对称位置同样登记。
            rows.append(j)
            cols.append(i)
            vals.append(value)
        norm_entries.append((i, j, pid, w))
        pids.append(pid)
        weights.append(w)

    missing = sorted(set(range(n)) - diag_seen)
    if missing:
        raise ContractViolation(f"以下位置缺少对角条目：{missing}")

    H = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(n, n)
    )
    H.sum_duplicates()

    abs_off = (H - sp.diags(H.diagonal())).tocsr()
    abs_off.data = np.abs(abs_off.data)
    gershgorin = H.diagonal() - np.asarray(abs_off.sum(axis=1)).ravel()
    if not np.all(np.isfinite(gershgorin)):
        raise ContractViolation("Gershgorin 下界出现非有限值")
    if float(np.min(gershgorin)) < min_curvature:
        bad = int(np.argmin(gershgorin))
        raise ContractViolation(
            "Gershgorin 强凸契约不成立："
            f"行 {bad} 下界 {gershgorin[bad]:.6g} < min_curvature {min_curvature:.6g}"
        )

    token = _stable_token(
        {
            "n": int(n),
            "entries": [list(e) for e in norm_entries],
            "parameters": {k: float(parameters[k]) for k in sorted(parameters)},
            "min_curvature": float(min_curvature),
        }
    )
    return Coupling(
        H=H,
        n=int(n),
        parameter_ids=tuple(pids),
        weights=np.asarray(weights, dtype=np.float64),
        entries=tuple(norm_entries),
        min_curvature=float(min_curvature),
        gershgorin=np.asarray(gershgorin, dtype=np.float64),
        token=token,
    )
