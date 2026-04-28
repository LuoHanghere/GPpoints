# POD-GP 贝叶斯低维后验推导

- 设温度场离散为向量 `y ∈ ℝ^N`，POD 截断到前 `r` 个模态：

\[ y \approx \mu + \Phi a \quad (\Phi \in \mathbb{R}^{N\times r},\ a \in \mathbb{R}^r) \]

- 其中 `μ` 为均值场，`Φ` 为 POD 基，`a` 为模态系数。
- 通过多输出 GP 在给定工况 `x` 下得到系数的先验：

\[ a \mid x \sim \mathcal{N}(\mu_a,\, \Sigma_a) \]

- 对场的先验即：

\[ y \mid x \sim \mathcal{N}\big(\mu + \Phi\mu_a,\, \Phi\Sigma_a\Phi^\top\big) \]

## 观测模型

- 选取 `m` 个测点，选择算子 `A \in \{0,1\}^{m\times N}` 提取对应分量。
- 观测 `z \in \mathbb{R}^m`：

\[ z = A y + \varepsilon = A\mu + A\Phi a + \varepsilon \]

- 噪声 `\varepsilon \sim \mathcal{N}(0,\, \Sigma_y)`，常取 `\Sigma_y = \sigma^2 I_m`。

- 记

\[ H = A\Phi \in \mathbb{R}^{m\times r},\quad b = A\mu \in \mathbb{R}^m \]

则似然：

\[ z \mid a \sim \mathcal{N}(\, b + H a,\, \Sigma_y \,) \]

## 系数后验（低维闭式）

- 先验：`a ~ N(μ_a, Σ_a)`
- 线性高斯观测：`z | a ~ N(b + H a, Σ_y)`

则系数后验 `p(a \mid z)` 为高斯，参数为：

\[ \Sigma_{a\mid z} = \Big( \Sigma_a^{-1} + H^\top \Sigma_y^{-1} H \Big)^{-1} \]

\[ \mu_{a\mid z} = \mu_a + \Sigma_{a\mid z}\, H^\top \Sigma_y^{-1} \big( z - b - H\mu_a \big) \]

- 若 `\Sigma_a` 或 `\Sigma_y` 数值不稳定，可在对角线上加扰动 `\lambda I` 保证可逆。

## 场后验重构

- 后验场均值与协方差：

\[ \mu_{y\mid z} = \mu + \Phi\mu_{a\mid z} \]

\[ \Sigma_{y\mid z} = \Phi\Sigma_{a\mid z}\Phi^\top \]

- 点值不确定度带宽（例如 95% 置信带半宽）：

\[ \mathrm{band}_{95\%} = 1.96\, \sqrt{\operatorname{diag}(\Sigma_{y\mid z})} \]

## 与全场贝叶斯更新的关系

- 全场方法直接在 `N` 维上更新：

\[ y \mid z \sim \mathcal{N}\big( \underbrace{\mu + K_{ao}(K_{oo}+\Sigma_y)^{-1}(z - A\mu)}_{\text{均值}},\ \underbrace{K_{aa} - K_{ao}(K_{oo}+\Sigma_y)^{-1}K_{oa}}_{\text{协方差}} \big) \]

- 其中 `K_{oo}`、`K_{ao}` 等是按测点与全场构造的核/协方差块。
- 若将场限制在 POD 子空间 `\mathcal{S} = \{ \mu + \Phi a \}`，则只需在 `r` 维上更新系数分布，计算规模由 `N` 降到 `r`：

\[ \mathcal{O}(r^3) \ll \mathcal{O}(N^3) \]

## 实现要点

- `H = \Phi[\text{obs\_indices}, :]`，`b = \mu[\text{obs\_indices}]`。
- 系数后验由上式闭式计算，场后验按 `\mu + \Phi\mu_{a\mid z}` 与 `\Phi\Sigma_{a\mid z}\Phi^\top` 重构。
- 与多输出 GP 集成：GP 预测给出 `\mu_a, \Sigma_a`，作为系数先验直接进入更新。

## 流程总览

1. 读入工况与温度场数据，执行 POD 得到 `\mu, \Phi, a_{1:n}`。
2. 用 GP 拟合 `x \mapsto a`，得到在目标工况下的 `\mu_a, \Sigma_a`。
3. 选择测点并采样 `z`，设定噪声协方差 `\Sigma_y`。
4. 闭式计算 `\mu_{a\mid z}, \Sigma_{a\mid z}`。
5. 重构后验场 `\mu_{y\mid z}, \Sigma_{y\mid z}`，并输出不确定度带宽与图像。

