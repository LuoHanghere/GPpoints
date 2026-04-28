# PDE 约束重构的完整数学流程

## 1. 问题设定
- 几何：设曲面流形 $\mathcal{M}$ 由三角网离散，顶点集合 $\{p_i\}_{i=1}^N$。
- 待估场：温度 $T:\mathcal{M}\to\mathbb{R}$，离散为顶点值向量 $\mathbf{T}\in\mathbb{R}^N$。
- 观测：选择索引集合 $O\subset\{1,\dots,N\}$，观测算子 $A\in\mathbb{R}^{|O|\times N}$ 取对应分量；
  $$\mathbf{y} = A\,\mathbf{T} + \boldsymbol{\varepsilon},\quad \boldsymbol{\varepsilon}\sim\mathcal{N}(\mathbf{0},\,\Sigma_y),\quad \Sigma_y=\operatorname{diag}(\sigma_1^2,\dots,\sigma_{|O|}^2).$$
- 先验均值：给定 $\boldsymbol{\mu}_0\in\mathbb{R}^N$。先验精度以 $\lambda I$ 近似表示数据外的正则（可视作零均值高斯先验的简化精度）。

## 2. 几何离散（拉普拉斯-贝尔特拉米）
- 余切权重矩阵 $W\in\mathbb{R}^{N\times N}$：对相邻顶点 $i$ 与 $j$ 的两侧三角形角 $\alpha,\beta$，
  $$W_{ij} = -\tfrac{1}{2}\,(\cot\alpha + \cot\beta),\quad i\neq j,\qquad W_{ii} = -\sum_{j\neq i} W_{ij}.$$
- 顶点面积矩阵 $M=\operatorname{diag}(m_i)$：每个三角形面积 $A_{\triangle}$ 平均分配到其三个顶点；$m_i$ 为汇总面积。
- 拉普拉斯-贝尔特拉米离散算子：
  $$L = M^{-1} W.$$
- 能量与正则：调和能量 $E[\mathbf{T}] \approx \mathbf{T}^\top W\,\mathbf{T}$，二阶正则通常使用 $L^\top L$。

## 3. 无 PDE 的后验估计（高斯过程视角）
- 记协方差核 $K(X,X')$（或从外部协方差取列得到 $K_{ao}$ 与 $K_{oo}$）。设观测噪声协方差 $\Sigma_y$。
- 后验均值：
  $$\boldsymbol{\mu}_{\text{post}} = \boldsymbol{\mu}_0 + K_{ao}\,\big(K_{oo}+\Sigma_y\big)^{-1}\big(\mathbf{y}-\boldsymbol{\mu}_{0,O}\big).$$
- 后验协方差（完整表达式）：
  $$\Sigma_{\text{post}} = K_{aa} - K_{ao}\,\big(K_{oo}+\Sigma_y\big)^{-1}\,K_{oa}.$$
  实践中常取对角近似用于不确定度展示：$\operatorname{diag}(\Sigma_{\text{post}})$。

## 4. PDE 软约束的 MAP 联合求解
- 物理模型：源项为 0 的热传导在稳态下满足 $\Delta_{\mathcal{M}} T = 0$。离散上通过 $L$ 约束 $\|L\mathbf{T}\|$ 的大小。
- 目标函数（异方差噪声）：
  $$\min_{\mathbf{T}} \ \tfrac{1}{2}\,(A\mathbf{T}-\mathbf{y})^\top\Sigma_y^{-1}(A\mathbf{T}-\mathbf{y}) + \tfrac{\sigma_p^2}{2}\,\|L\mathbf{T}\|^2 + \tfrac{\lambda}{2}\,\|\mathbf{T}-\boldsymbol{\mu}_0\|^2.$$
- 法方程：
  $$\Big(A^\top\Sigma_y^{-1}A + \sigma_p^2\,L^\top L + \lambda I\Big)\,\mathbf{T} = A^\top\Sigma_y^{-1}\mathbf{y} + \lambda\,\boldsymbol{\mu}_0.$$
- 加权扩展（逐点加权的 PDE 项）：若引入对角加权 $D_w=\operatorname{diag}(w_i)$，则物理项为 $\tfrac{\sigma_p^2}{2}\,\|D_w^{1/2}L\mathbf{T}\|^2$，法方程改为
  $$\Big(A^\top\Sigma_y^{-1}A + \sigma_p^2\,L^\top D_w L + \lambda I\Big)\,\mathbf{T} = A^\top\Sigma_y^{-1}\mathbf{y} + \lambda\,\boldsymbol{\mu}_0.$$
  加权可依据不确定度、到观测最近距离、拉普拉斯残差等策略构造 $w_i$。
- 谱归一化：为提升数值稳健性，可用功率迭代近似 $\rho = \lambda_{\max}(L^\top L)$，改用 $\tilde{L} = L/\sqrt{\rho}$，使 $\sigma_p$ 的尺度与网格尺度解耦。

## 5. Tikhonov 平滑（对后验均值的二次正则）
- 在无 PDE 后验均值 $\boldsymbol{\mu}_{\text{post}}$ 上进行平滑：
  $$\min_{\mathbf{s}} \ \tfrac{1}{2}\,\|\mathbf{s}-\boldsymbol{\mu}_{\text{post}}\|^2 + \tfrac{\lambda}{2}\,\mathbf{s}^\top L^\top L\,\mathbf{s}.$$
- 等价线性系统：
  $$(I+\lambda L^\top L)\,\mathbf{s} = \boldsymbol{\mu}_{\text{post}}.$$

## 6. 梯度下降平滑（含谱归一化）
- 以 $\mathbf{m}_0$ 为基线（可取 $\boldsymbol{\mu}_{\text{post}}$ 或 $\boldsymbol{\mu}_0$），优化
  $$\min_{\mathbf{s}} \ \tfrac{1}{2}\,\|\mathbf{s}-\mathbf{m}_0\|^2 + \tfrac{\sigma_p^2}{2}\,\mathbf{s}^\top L^\top L\,\mathbf{s}.$$
- 梯度更新：
  $$\mathbf{s}_{k+1} = \mathbf{s}_k - \eta\,\Big((\mathbf{s}_k-\mathbf{m}_0) + \sigma_p^2\,L^\top L\,\mathbf{s}_k\Big).$$
- 步长选择：令 $\rho\approx \lambda_{\max}(L^\top L)$，取 $\eta\in\big(0,\,\tfrac{2}{1+\sigma_p^2\rho}\big)$；或先归一化 $L$ 再用固定步长。

## 7. 噪声规则（区间与异方差）
- 异方差噪声以对角协方差 $\Sigma_y=\operatorname{diag}(\sigma_i^2)$ 表示。
- 当启用 PDE 约束时，可令 $\sigma_i=\sigma_{\min}$（区间下界），以增强数据项的权重一致性；未启用 PDE 时，$\sigma_i$ 可在 $[\sigma_{\min},\sigma_{\max}]$ 独立采样。
- 该规则直接体现在 MAP 法方程中的 $A^\top\Sigma_y^{-1}A$ 与右端项 $A^\top\Sigma_y^{-1}\mathbf{y}$。

## 8. 参数作用与平衡
- $\sigma_p$：物理约束强度；越大越强调 $L\mathbf{T}\approx\mathbf{0}$，可能牺牲数据拟合。
- $\lambda$：对先验均值的拉回强度；用于在数据稀疏时保证稳健性。
- $\Sigma_y$：观测噪声协方差；控制数据项的相对权重与各点的可靠性。
- 加权 $D_w$：在空间上选择性地增强/削弱 PDE 约束（不确定度、距离、残差等依据）。

## 9. 总结
- 无 PDE 时的后验由高斯过程条件化给出；
- 引入 PDE 软约束的 MAP 联合，将数据一致性、物理平滑与先验拉回统一到一个二次优化问题；
- Tikhonov与梯度下降平滑提供了后处理的物理一致化途径；
- 谱归一化与异方差处理确保数值稳定与噪声一致性。