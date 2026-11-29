"""不依赖层状态的小型输入工具。"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def parse_bounds(
    lower: Sequence[float | None], upper: Sequence[float | None]
) -> tuple[np.ndarray, np.ndarray]:
    """把 JSON 风格的 null 边界翻译成 ±inf；固定量由两侧相等识别。"""
    lo = np.array([-np.inf if v is None else float(v) for v in lower],
                  dtype=np.float64)
    up = np.array([np.inf if v is None else float(v) for v in upper],
                  dtype=np.float64)
    return lo, up
