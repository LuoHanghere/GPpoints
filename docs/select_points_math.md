# 选点算法数学说明（select_points_dopt.py）

本文档面向“纯数学过程”，系统阐述协方差驱动的贪心选点的理论基础与推导，包括 D-opt 与 A-opt 准则、单点增量的 Schur 补与行列式/迹的更新关系，以及与高斯过程（Gaussian Process, GP）后验的连接。全部推导不涉及代码实现细节（路径、读取方式等）。

## 记号与数据来源
- `N`：离散空间中的节点总数。
- `K ∈ ℝ^{N×N}`：场的先验协方差矩阵（由核或经验协方差给出）。
- `σ^2`：观测噪声方差（脚本参数 `noise_var`）。
- `S`：已选点索引集合，大小 `s = |S|`；`K_SS` 表示在 `S` 上的子矩阵，`K_{:,S}` 表示整行对 `S` 列的子矩阵。
- `L`：`K_SS + σ^2 I` 的 Cholesky 下三角因子（`L L^T = K_SS + σ^2 I`），通过增量 Block-Cholesky 维护。
- `k_{S,c}`：候选点 `c` 与已选点集 `S` 的协方差向量；`k_{c,c}` 为候选点的方差（对角元素）。

## 观测模型与后验
设目标场 `f ∼ 𝒩(0, K)`，在索引集合 `S` 上进行带噪观测：`y_S = f_S + ε`，其中 `ε ∼ 𝒩(0, σ^2 I)` 独立于 `f`。

- 在 `S` 上的观测协方差为 `K_SS + σ^2 I`。
- 针对任意“测试点集” `*`，其与 `S` 的联合协方差为
  \[
  \begin{pmatrix}
  K_{**} & K_{*S} \\
  K_{S*} & K_{SS} + σ^2 I
  \end{pmatrix}.
  \]
由高斯条件分布公式可得，在给定 `y_S` 后，`f_*` 的后验协方差（与观测值无关）为
\[
\operatorname{Cov}(f_* \mid y_S)
= K_{**} - K_{*S} (K_{SS} + σ^2 I)^{-1} K_{S*}.
\]
该式揭示：选点的核心是通过 `(K_{SS} + σ^2 I)^{-1}` 对整体不确定性（如迹或行列式）进行抑制。

## D-opt 准则与增量推导
D-opt 旨在最大化观测的“信息体积”，在高斯模型下等价于最大化
\[
\mathcal{I}(S) = \tfrac{1}{2} \log \det(I + σ^{-2} K_{SS})
= \tfrac{1}{2} \big(\log \det(K_{SS} + σ^2 I) - |S| \log σ^2\big).
\]
考虑贪心地从 `S` 增加一个新点 `c`。令当前矩阵 `A = K_{SS} + σ^2 I \in ℝ^{s×s}`，加入 `c` 后的增广为
\[
\tilde{A} = \begin{pmatrix} A & k_{Sc} \\ k_{cS} & k_{cc} + σ^2 \end{pmatrix},
\]
其中 `k_{Sc} = K_{S,c}`，`k_{cS} = k_{Sc}^T`，`k_{cc} = K_{c,c}`。

利用分块行列式公式（Schur 补）：
\[
\det(\tilde{A}) = \det(A)\, \big( k_{cc} + σ^2 - k_{cS}^T A^{-1} k_{Sc} \big) = \det(A)\, \beta^2,
\]
定义
\[
\beta^2 := k_{cc} + σ^2 - k_{cS}^T (K_{SS} + σ^2 I)^{-1} k_{Sc}.
\]
于是信息增量为
\[
\Delta \mathcal{I}(c \mid S) = \tfrac{1}{2}\big( \log \det(\tilde{A}) - \log \det(A) - \log σ^2 \big)
= \tfrac{1}{2}\log \frac{\beta^2}{σ^2}
= \tfrac{1}{2}\log\big(1 + \tfrac{\beta^2 - σ^2}{σ^2}\big).
\]
记“无噪边际方差”
\[
\tau(c \mid S) := k_{c,c} - k_{cS}^T (K_{SS} + σ^2 I)^{-1} k_{Sc} = \beta^2 - σ^2,
\]
则有简洁表达 `Δ𝓘 = ½·log(1 + τ/σ^2)`。这给出 D-opt 贪心时的逐点打分：选择使 `τ` 最大的候选。

## A-opt 准则与增量推导
A-opt 旨在最小化后验总体不确定性的“平均值”，常用指标为后验协方差的迹：
\[
J(S) = \operatorname{Tr}\big( K_{**} - K_{*S} (K_{SS} + σ^2 I)^{-1} K_{S*} \big).
\]
当向 `S` 增加一点 `c` 时，记
\[
v := (K_{SS} + σ^2 I)^{-1} k_{Sc}, \quad r := K_{*,c} - K_{*,S} v,
\]
以及上节的 `β^2`。利用一次测点的后验增量性质可得
\[
\operatorname{Cov}_{\text{new}}(f_*) = \operatorname{Cov}_{\text{old}}(f_*) - \frac{r\, r^T}{\beta^2},
\]
因此迹的下降量为
\[
\Delta J(c \mid S) = \frac{\|r\|_2^2}{\beta^2}.
\]
A-opt 贪心的逐点打分即为使 `\|r\|^2/β^2` 最大的候选，从而获得最大的全局方差衰减。该式展示了：`r` 是新点对整体的“新信息成分”（扣除了已选点可解释的部分），`β^2` 则是其与噪声/条件数的校正项。

## 近似打分与二阶段精炼的动机
直接对所有候选计算 `r` 需要读取每个候选的整列协方差且做解算，成本高。为此常用“粗筛→精算”的二阶段策略：

- 粗筛：以近似 `τ(c \mid S) ≈ \text{const} - \text{diag}(K_{cS} (K_{SS} + σ^2 I)^{-1} K_{Sc})` 计算所有候选的分数，取前 `k`。
- 精算：仅对前 `k` 个精确计算 D-opt 的 `τ` 或 A-opt 的 `\|r\|^2/β^2`，选择最优者加入集合。

该策略在保证打分一致性的同时显著降低总计算与数据访问成本。

## 空间分散的正则项（防聚集）
在部分场景中，为避免候选过度靠近已选点导致的病态（条件数恶化），可在打分上引入空间分散正则：
\[
\text{score}(c) \leftarrow \text{score}(c) - \frac{\lambda}{\min_{s\in S} \|x_c - x_s\| + \varepsilon}, \quad \lambda>0.
\]
该项不改变 D/A-opt 的核心目标，但以软约束形式鼓励更分散的布局。

## 总结
- D-opt：逐点增益 `Δ𝓘 = ½·log(1 + τ/σ^2)`，其中 `τ = k_{c,c} - k_{cS}^T (K_{SS} + σ^2 I)^{-1} k_{Sc}`。
- A-opt：逐点方差衰减 `ΔJ = \|r\|^2/β^2`，其中 `r = K_{*,c} - K_{*,S} (K_{SS} + σ^2 I)^{-1} k_{Sc}`，`β^2 = k_{c,c} + σ^2 - k_{cS}^T (K_{SS} + σ^2 I)^{-1} k_{Sc}`。
- 两者都可用贪心 + Schur 补增量更新实现；二阶段策略兼顾精度与复杂度；空间正则可提升数值稳健性。

> 注：以上推导建立在高斯过程先验与线性高斯观测模型之上；若先验/噪声模型或目标函数（如 E-opt、G-opt）发生变化，需据此调整相应增量公式与打分准则。

## 贪心步骤的近似打分（粗筛）
当已选集合 `S` 非空时，为避免每次都读取整列协方差，先用近似分数对所有候选进行粗筛：

- 已维护 `K_{:,S}`（列堆叠），对每个候选集合 `R` 计算：
  - `K_cS = K_{R,S}`，`V = (K_SS + σ^2 I)^{-1} K_{S,R}`，实现上用 `torch.cholesky_solve(K_cS.T, L)`。
  - 近似的噪声外边际方差（noiseless tau）向量：
    - `τ_vec ≈ diag_const − diag(K_cS V)^T`，其中 `diag_const` 近似为对角常数 `K_{c,c}`（对平稳核/经验近似成立）。
- D-opt 粗筛：按 `τ_vec` 取前 `k = refine_top_k` 个候选进入精算；A-opt 粗筛使用“近似方差下降”同样取前 `k`。

## 二阶段精炼与真实打分（精算）
对粗筛得到的前 `k` 个候选逐一做“精算”，此时需要读取候选点 `c` 的整列协方差 `K_{:,c}`：

1) Block-Cholesky 的关键量：
- 解 `w = L^{-1} k_{S,c}`（实现：`w = solve_triangular(L, k_{S,c})`；当前代码用 `torch.triangular_solve`）。
- `β^2 = k_{c,c} + σ^2 − ||w||^2`，对应将 `c` 并入后 `K_SS + σ^2 I` 的 Schur 补；`β = √max(β^2, 1e−12)`。

2) D-opt 的真实打分：
- `score_D(c) = τ_exact(c) = k_{c,c} − ||w||^2`（即 noiseless tau）。
- 直观上，`τ_exact` 越大，加入该点后协方差行列式增幅越大，符合 D-opt 最大化 `log det(K_SS + σ^2 I)` 的动机。

3) A-opt 的真实打分近似：
- 设 `v = (K_SS + σ^2 I)^{-1} k_{S,c}`（实现：`v = cholesky_solve(k_{S,c}, L)`）。
- 全局残差向量 `r = K_{:,c} − K_{:,S} v`。
- 近似评分：`score_A(c) ≈ ||r||^2 / β^2`，代表将 `c` 并入后对整体方差（trace）的衰减强度；分母 `β^2` 起到噪声/条件数归一化作用。

4) 防聚集惩罚（可选）：
- 若启用 `repel_weight > 0`，对评分施加空间分散项：
  - `score ← score − repel_weight / (min_d + 1e−6)`，其中 `min_d` 是候选点到已选点集的最小欧氏距离。
- 该惩罚鼓励点集空间分散，缓解近邻导致的病态。

## 选择与增量更新（Block-Cholesky）
确定评分最高的候选 `c*` 后，执行增量更新：

- 构造新的下三角因子：
  - 令当前 `L ∈ ℝ^{s×s}`，扩展为 `L_new ∈ ℝ^{(s+1)×(s+1)}`：
    - `L_new[:s,:s] = L`，`L_new[s,:s] = w^T`，`L_new[s,s] = β`。
  - 此时 `L_new L_new^T = K_{S∪{c*},S∪{c*}} + σ^2 I`。
- 维护 `K_{:,S}` 列堆叠：拼接 `K_{:,c*}` 形成新的列块。

## 信息增益与目标函数
- 单步互信息增益（对高斯模型）：
  - 定义 noiseless tau 为 `τ_noiseless = β^2 − σ^2`（即 `k_{c,c} − ||w||^2`）。
  - 单步增益：`ΔI(c) = ½ · log(1 + τ_noiseless / σ^2)`。
- 总互信息增益：
  - `I_total = ½ · (log det(K_SS + σ^2 I) − s · log σ^2)`；实现中用 `L` 的对角：`log det(K_SS + σ^2 I) = 2 · Σ_i log L_{ii}`。
- D-opt 贪心对应每步最大化 `ΔI`（或等价近似），A-opt 贪心对应每步最大化对 trace 的近似下降。

## 参数含义与影响
- `criterion ∈ {D, A}`：选择 D-opt 或 A-opt。
- `noise_var (σ^2)`：观测噪声方差，仅参与评分与 `L` 的稳定性；选点阶段不生成随机噪声样本。
- `refine_top_k`：粗筛后进入精算的候选数；越大评分越准确但耗时更长。
- `repel_weight`：空间防聚集权重；值越大点集越分散，可能牺牲纯粹信息增益最优性。
- `margin`：限制候选在内域（当前仅作用 `x,y`）。
- `reader`：协方差列读取后端优先级（`feather`→`pyarrow`→`polars`→`pandas`）。

## 数值细节与稳定性
- 使用 `torch.cholesky_solve` 与 `torch.triangular_solve` 基于因子 `L` 进行解算；未来可迁移到 `torch.linalg.solve_triangular`。
- 对 `β^2` 与 `τ` 使用下限裁剪（`min=1e−12`）避免负值与数值不稳定。
- 精算阶段需读取候选整列协方差，I/O 成本随 `refine_top_k` 增大；首次运行会将 CSV 转 Feather 以降低列读取开销。

## 与实现对应的关键代码位置
- 候选集与首点：`select_interior_candidates(...)` 与首点打破平局逻辑（质心最远）。
- 粗筛：`tau_vec` 的构造与 `top-k` 选择。
- 精算（A-opt/D-opt）：读取 `K_{:,c}`、计算 `w`、`β^2`、`v`、`r` 并打分。
- 增量更新：构建 `L_new`，维护 `K_{:,S}` 列块。
- 信息增益：`info_gains.append(½ · log(1 + τ_noiseless / σ^2))` 与最终 `logdet` 计算。

## 小结与实践建议
- 若追求稳定、抗噪：提高 `refine_top_k`（如 200），设置轻量 `repel_weight`（如 0.05），并使用适度 `margin`（如 0.2）。
- D-opt 偏向提升行列式（体积）稳定性，A-opt 偏向降低整体方差（trace）；两者在协方差结构与边界效应下表现不同。
- 协方差读列是瓶颈，优先使用 Feather；必要时调小 `refine_top_k` 以提升速度。

> 注：本文档对应当前实现的近似/精算流程与数值约定；在核函数替换、协方差结构改变或稳定性策略调整时，相关公式与实现细节需相应更新。