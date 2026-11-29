"""交换资料（cases.json 结构）到平衡层的加载辅助。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .layer import CouplingSpec, EquilibriumLayer, Limits, Tolerances


def load_case_document(path: str | Path) -> dict[str, Any]:
    """读取交换约定格式的 JSON 资料。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def layer_from_document(doc: dict[str, Any]) -> EquilibriumLayer:
    """从资料文档构造平衡层（耦合、容差、资源限制均来自文档）。"""
    n = len(doc["lower"])
    spec = CouplingSpec(
        entries=doc["entries"],
        parameters=doc["parameters"],
        n=n,
        min_curvature=float(doc["tolerances"]["min_curvature"]),
    )
    return EquilibriumLayer(
        spec,
        tolerances=Tolerances(
            kkt=float(doc["tolerances"]["kkt"]),
            boundary_tol=float(doc["tolerances"]["boundary_tol"]),
            adjoint=float(doc["tolerances"]["adjoint"]),
        ),
        limits=Limits(
            workspace_bytes=int(doc["limits"]["workspace_bytes"]),
            chain_nodes=int(doc["limits"]["chain_nodes"]),
        ),
    )
