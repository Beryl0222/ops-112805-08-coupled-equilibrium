# 带盒约束的学习型二次平衡层

本项目保存可独立交换的合成张量和相关资料，并提供一个纯 Python CPU（NumPy/SciPy）
可调用的平衡层 `eqlayer`。输入字段含义见 [交换约定](exchange.md)，参考输入位于
`examples/cases.json`。

使用 Python 3.11.2。安装固定依赖后，可查看参考输入并验证资料与实现：

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
```

## 层在做什么

每个批项求解严格凸盒约束二次规划

```
min 1/2 xᵀ H x − fᵀ x    s.t. lower ≤ x ≤ upper
```

- 耦合 `H` 由镜像上三角条目 `[i, j, 参数ID, 权重]` 与共享参数装配，全程保持
  CSR 稀疏，任何代码路径都不会物化为稠密矩阵；
- 构造时按 Gershgorin 下界证明 `H` 的严格正定性，不达标直接抛
  `ContractViolation`（无效资料）；
- `lower/upper` 中的 `null` 分别表示 `−∞/+∞`，即该侧不设限；
- `lower == upper` 的位置是固定量：可以把力通过耦合传给其它变量，但不参与
  自身的自由解。

## 快速上手

```python
from eqlayer import EquilibriumLayer, CouplingSpec, layer_from_document

# 方式一：直接从交换资料构造
layer = layer_from_document(load_case_document("examples/cases.json"))

# 方式二：显式资料
layer = EquilibriumLayer(
    CouplingSpec(entries, parameters, n, min_curvature=0.1),
    tolerances={"kkt": 1e-9, "boundary_tol": 1e-8, "adjoint": 1e-10},
    limits={"workspace_bytes": 131072, "chain_nodes": 6000},
)

# 预测：新负荷下自动以上一次平衡解作为数值建议（界限一致时才复用）
pred = layer.predict(forces, lower, upper)

# 训练：平衡后按本次活动集合求隐式伴随
out = layer.train(forces, lower, upper, upstream=loss_grad_wrt_x)
```

### 结果状态三态，严格区分两类失败

| `status`            | 含义                                               |
| ------------------- | -------------------------------------------------- |
| `equilibrated`      | 在 `kkt` 容差内通过可行性、站立性、互补性三项验证  |
| `unconverged`       | 资料有效，但 `chain_nodes` 预算内未达到平衡        |
| `invalid_input`     | 单项数据无效（NaN、长度不符、`lower > upper` 等）  |

共享耦合的契约问题（曲率、索引、参数缺失）在构造层时即抛 `ContractViolation`，
与单项数据问题分开。批处理 `solve_batch` 不会被单项坏数据中断。

### 实际夹紧方向与三项残差

`result.directions` 逐位置给出本次实际判定：`CLAMP_LOWER(-1)`、`FREE(0)`、
`CLAMP_UPPER(1)`、`FIXED(2)`。每次调用独立重新判定，上一实例的活动方向不会
替代本次判断；用户提供的初值（`x0`）只作数值建议，越界或含 NaN 时被静默丢弃
并冷启动，不改变实例本身的有效性。

三个最大残差分别可在 `feasibility_residual`、`stationarity_residual`、
`complementarity_residual` 中核对。

### 临界限位：只可前向消费

当某位置贴界且站立残差在 `kkt` 容差内，边界活动与内部自由两种身份同时成立，
活动集合不唯一。此时整个受影响的耦合连通块被标记 `blocked`：

- 前向数值仍然有效，`is_prediction_valid()` 为真；
- 训练资格撤销，`is_training_valid()` 为假，原因写入
  `credential.forward_only_reasons`；
- 伴随仍会计算，但被屏蔽位置的梯度通过 `grad_forces_mask` 与
  `grad_parameters_valid` 显式标注为不可消费，绝不静默选用某一边的梯度。

### 隐式伴随

对本次确认的自由面 `F` 求解稀疏伴随方程 `H_FF λ = −upstream_F`，得到

```
dL/df|_F = −λ          dL/dθ_k = Σ_edges w_k (x_i λ_j + x_j λ_i)
```

固定量上的耦合仍通过 `H_FP x_P` 进入其它变量的方程，因此参数梯度天然包含
固定量贡献。伴随按自由面连通块逐块求解，最大方程残差写入 `adjoint_residual`，
超过 `adjoint` 容差时训练资格同样撤销。

### 凭据与复验

每次平衡求解颁发一个 `Credential`，指纹覆盖耦合（含参数值）、外力、上下界与
容差。界限或负荷改变后旧指纹立即对不上：

```python
layer.revalidate(result)
# {"input_unchanged": ..., "prediction_valid": ..., "training_valid": ...}
```

预测者在新负荷下快速再调用时，可先复验旧前向凭据；训练者持有先前返回的凭据
时，可在界限改变后确认本次训练资格是否仍然有效。

## 资源约束

- 不形成稠密 Hessian：仅 CSR 稀疏矩阵向量积与稀疏主元求解；
- 不持续保留迭代历史：求解器只持有当前/上一迭代点，结果只返回最终解、残差与
  凭据，调用间仅保留一份暖启动解；
- `chain_nodes` 限制单项稀疏矩阵向量积/求解次数，耗尽即报 `unconverged`；
- `workspace_bytes` 限制调用间持续保留的工作内存，超预算抛 `WorkspaceLimit`。

## 模块组织

| 模块             | 职责                                             |
| ---------------- | ------------------------------------------------ |
| `eqlayer/coupling.py`  | 稀疏耦合装配与 Gershgorin 强凸契约          |
| `eqlayer/qp.py`        | 投影 FISTA + 活动面 Newton 抛光求解器       |
| `eqlayer/verify.py`    | 独立 KKT 验证、夹紧方向、临界连通块屏蔽     |
| `eqlayer/adjoint.py`   | 分块隐式伴随与梯度掩码                      |
| `eqlayer/credential.py`| 输入指纹凭据与两类有效性复验                |
| `eqlayer/layer.py`     | 批处理、暖启动、预算与对外 API              |
