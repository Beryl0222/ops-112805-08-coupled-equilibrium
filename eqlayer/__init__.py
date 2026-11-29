"""带盒约束的学习型二次平衡层（CPU，稀疏，隐式伴随）。"""

from .adjoint import AdjointReport, implicit_adjoint
from .coupling import Coupling, build_coupling
from .credential import Credential, EquilibriumResult
from .errors import ContractViolation, EquilibriumLayerError, WorkspaceLimit
from .io import layer_from_document, load_case_document
from .layer import (
    CouplingSpec,
    EquilibriumLayer,
    Limits,
    Tolerances,
    parse_bounds,
)
from .verify import (
    CLAMP_LOWER,
    CLAMP_UPPER,
    FIXED,
    FREE,
    KktReport,
    verify_kkt,
)

__all__ = [
    "AdjointReport",
    "CLAMP_LOWER",
    "CLAMP_UPPER",
    "ContractViolation",
    "Coupling",
    "CouplingSpec",
    "Credential",
    "EquilibriumLayer",
    "EquilibriumLayerError",
    "EquilibriumResult",
    "FIXED",
    "FREE",
    "KktReport",
    "Limits",
    "Tolerances",
    "WorkspaceLimit",
    "build_coupling",
    "implicit_adjoint",
    "layer_from_document",
    "load_case_document",
    "parse_bounds",
    "verify_kkt",
]
