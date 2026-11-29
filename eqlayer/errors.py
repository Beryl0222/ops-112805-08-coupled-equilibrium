"""平衡层的异常类型。

无效资料（违反输入契约）与"资料有效但本次未达平衡"通过不同通道区分：

* 契约级问题抛出 :class:`ContractViolation`；
* 单项数据问题（NaN、初值不可用等）在结果中以 ``status="invalid_input"`` 返回；
* 资料有效但迭代预算内达不到容差，在结果中以 ``status="unconverged"`` 返回。
"""


class EquilibriumLayerError(Exception):
    """所有平衡层错误的基类。"""


class ContractViolation(EquilibriumLayerError):
    """耦合资料违反强凸输入契约（含索引、参数、Gershgorin 曲率阈值）。"""


class WorkspaceLimit(EquilibriumLayerError):
    """保留内存超出 ``limits.workspace_bytes``，或迭代链超出 ``chain_nodes``。"""
