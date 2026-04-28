# Hmc_Laplace_Varational 方法说明与数学过程

## 0. 算例流程（脚本执行）
- 生成二维正方形网格：`src/reconstruct/HMC_Laplace_Varational.py:239`，得到节点 `nodes ∈ \mathbb{R}^{N×2}`。
- 随机选取 RBF 中心并构造特征：`src/reconstruct/HMC_Laplace_Varational.py:314`、`src/reconstruct/HMC_Laplace_Varational.py:316` 与特征函数 `src/reconstruct/HMC_Laplace_Varational.py:40`。
- 维度设定：`d = \text{num\_rbf} + 1`（最后一维为偏置项），见 `src/reconstruct/HMC_Laplace_Varational.py:317`。
- 采样 Laplace 先验权重并生成真实场：`src/reconstruct/HMC_Laplace_Varational.py:318` 至 `src/reconstruct/HMC_Laplace_Varational.py:320`。

$$
w_j \sim \mathrm{Laplace}(0,\,s),\quad s = \frac{1}{\max(1,\,\lambda_{\text{l1}})},\quad y_{\text{true}} = \tanh\big(\Phi_{\text{all}} w\big)
$$

- 选择观测点并加入噪声：`src/reconstruct/HMC_Laplace_Varational.py:321` 至 `src/reconstruct/HMC_Laplace_Varational.py:323`。

$$
y_{\text{obs}} = y_{\text{true}}[\text{obs\_indices}] + \epsilon,\quad \epsilon \sim \mathcal{N}(0,\,\sigma^2 I)
$$

- MAP 与 Laplace：`src/reconstruct/HMC_Laplace_Varational.py:326` 至 `src/reconstruct/HMC_Laplace_Varational.py:331`。
  - 返回 `w_{\text{map}}`，并用数值对角 Hessian 近似形成高斯近似（见下文 2.1）。
- NUTS 采样与后验预测均值：`src/reconstruct/HMC_Laplace_Varational.py:332` 至 `src/reconstruct/HMC_Laplace_Varational.py:341`。

$$
\hat{y}_{\text{NUTS}}(x) = \frac{1}{S} \sum_{s=1}^{S} \tanh\big(\Phi_{\text{all}}(x)^{\top} w^{(s)}\big)
$$

  其中 `w^{(s)}` 为 NUTS 采样得到的权重样本；接受率打印于 `src/reconstruct/HMC_Laplace_Varational.py:376`。
- VI 推断与预测：`src/reconstruct/HMC_Laplace_Varational.py:342` 至 `src/reconstruct/HMC_Laplace_Varational.py:346`。

$$
q(w) = \mathcal{N}(\mu,\,\mathrm{diag}(\sigma^2)),\quad \hat{y}_{\text{VI}}(x) = \tanh\big(\Phi_{\text{all}}(x)^{\top} \mu\big)
$$

  注：更稳健的预测可使用 MC 估计 $\mathbb{E}_{q}[\tanh(\Phi w)]$。
- 指标计算与结果绘图：`src/reconstruct/HMC_Laplace_Varational.py:347` 至 `src/reconstruct/HMC_Laplace_Varational.py:372`。
  - 指标：RMSE/RelErr；输出图：方法对比、真实场、三法重构、2×2 面板图。

## 1. 模型设定（二维正方形）
- **网格**：在 `[0,1]×[0,1]` 上生成等间距二维网格，节点数为 `nx×ny`。
- **特征**：以随机选取的 `num_rbf` 个中心构造 RBF 特征 `Φ(x)`。

$$
\Phi_i(x) = \exp\big(-\beta\,\|x - c_i\|^2\big)
$$

- **非线性预测**（权重 `w` 包含最后一位的偏置项 `b`）：

$$
y(x) = \tanh\big(\Phi(x)^{\top} w_{1:-1} + w_{-1}\big)
$$

- **观测模型**（选取索引 `obs_indices`）：

$$
y_{\text{obs}} = y_{\text{true}}[\text{obs\_indices}] + \epsilon,\quad \epsilon \sim \mathcal{N}(0,\,\sigma^2 I_m)
$$

- **先验分布**（Laplace 的平滑 L1 近似）：

$$
p(w) \propto \exp\!\left(-\lambda \sum_j \sqrt{w_j^2 + \epsilon_{\text{l1}}^2}\right)
$$

- **负对数后验目标函数 (Potential Energy)**：

$$
U(w) = \frac{1}{2\sigma^2}\Big\| y_{\text{obs}} - \tanh\big(\Phi_{\text{obs}} w\big) \Big\|^2 + \lambda \sum_j \sqrt{w_j^2 + \epsilon_{\text{l1}}^2}
$$

- **代码位置**：
  - 特征与预测：`src/reconstruct/HMC_Laplace_Varational.py:40`、`src/reconstruct/HMC_Laplace_Varational.py:45`。
  - 目标与梯度：`src/reconstruct/HMC_Laplace_Varational.py:51`、`src/reconstruct/HMC_Laplace_Varational.py:58`。

## 2. 推断方法详细原理

### 2.1 Laplace 近似 (Laplace Approximation)
Laplace 近似的核心思想是用一个高斯分布 $q(w) \approx \mathcal{N}(w | w_{MAP}, \Sigma)$ 来局部逼近目标后验分布 $p(w|D)$。在代码中，该过程严格分为两步：

**第一步：最大后验估计 (MAP Estimation)**
- **目标**：寻找使负对数后验 $U(w)$ 最小化的参数 $w_{MAP}$。
- **实现细节**：
  - 使用 `torch.optim.Adam` 优化器。
  - 损失函数即为定义的 $U(w)$（负对数似然 + 平滑 L1 正则）。
  - 通过 `map_iters` 次迭代，记录并返回使 $U(w)$ 达到最小值的 `best_w`。
- **代码引用**：`src/reconstruct/HMC_Laplace_Varational.py:135` (`run_map`)。

**第二步：Hessian 矩阵与协方差估计**
- **原理**：在 $w_{MAP}$ 处对 $U(w)$ 进行二阶泰勒展开，后验分布近似为高斯，其精度矩阵（Precision Matrix）为 Hessian 矩阵 $H$。因此协方差矩阵 $\Sigma = H^{-1}$。
- **数值近似**：由于全 Hessian 矩阵计算昂贵且存储困难，代码中采用 **对角化数值近似 (Diagonal Numerical Approximation)**。
- **计算公式**：对于每个维度 $j$，使用中心差分法计算二阶导数：
  $$
  H_{jj} \approx \frac{U(w_{MAP} + h e_j) - 2U(w_{MAP}) + U(w_{MAP} - h e_j)}{h^2}
  $$
  其中 $h$ 是微小步长（代码中取 `1e-3`）。为了数值稳定性，对 $H_{jj}$ 进行了 `clamp(min=1e-8)` 处理。
- **后验构建**：$q_{\text{Laplace}}(w) = \mathcal{N}(w | w_{MAP}, \text{diag}(H^{-1}))$。
- **代码引用**：`src/reconstruct/HMC_Laplace_Varational.py:150` (`hessian_diag_numeric`)。

### 2.2 变分推断 (Variational Inference, VI)
变分推断将后验推断转化为优化问题，寻找变分分布族 $q_\phi(w)$ 中最接近真实后验 $p(w|D)$ 的分布（通过最小化 KL 散度）。

**第一步：均值场高斯假设 (Mean Field Gaussian)**
- **假设**：后验分布的各维度相互独立，每个维度服从高斯分布。
  $$
  q(w) = \prod_{j=1}^d \mathcal{N}(w_j | \mu_j, \sigma_j^2)
  $$
- **变分参数**：$\phi = \{ \mu, \log \sigma \}$。代码中直接优化 `mu` 和 `log_sigma`（对数标准差），以保证 $\sigma$ 始终为正。

**第二步：优化目标 - 证据下界 (ELBO)**
- **目标**：最大化 ELBO $\mathcal{L}(\phi)$，这等价于最小化 $KL(q(w) || p(w|D))$。
  $$
  \mathcal{L} = \mathbb{E}_{q}[\log p(y|w)] + \mathbb{E}_{q}[\log p(w)] - \mathbb{E}_{q}[\log q(w)]
  $$
- **代码实现**：最小化 Loss $= -\mathcal{L}$。

**第三步：蒙特卡洛梯度估计 (MC Gradient Estimation)**
- **重参数化技巧 (Reparameterization Trick)**：为了使梯度可导，采样过程重写为：
  $$
  w = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
  $$
- **ELBO 计算细节**（对 `mc_samples` 个样本取平均）：
  1.  **Log Likelihood**: $\log p(y|w) = -\frac{1}{2\sigma^2} \|y - \tanh(\Phi w)\|^2$
  2.  **Log Prior**: $\log p(w) = -\lambda \sum \sqrt{w^2 + \epsilon_{l1}^2}$
  3.  **Entropy Term (Log q)**: $\log q(w) = \sum (-\frac{1}{2}\epsilon^2 - \log \sigma + C)$
- **代码引用**：`src/reconstruct/HMC_Laplace_Varational.py:162` (`run_vi`)。

### 2.3 No-U-Turn Sampler (NUTS)
NUTS 是一种自适应的哈密顿蒙特卡洛 (HMC) 方法，无需手动设定步数。

- **能量函数**：$H(w,r) = U(w) + \frac{1}{2} r^T r$。
- **递归构建**：通过 `_nuts_build_tree` 递归地沿时间轴正向或反向扩展轨迹，直到满足 U-Turn 条件（轨迹两端距离不再增加）。
- **切片采样**：引入辅助变量 $u$，只接受 $H(w', r') \leq H(w, r) - \log u$ 的状态，保证详细平衡。
- **代码引用**：
  - Leapfrog 积分：`src/reconstruct/HMC_Laplace_Varational.py:64`。
  - 树构建：`src/reconstruct/HMC_Laplace_Varational.py:72`。
  - 主循环：`src/reconstruct/HMC_Laplace_Varational.py:98`。

## 3. 指标与输出
- **精度**：
  $$
  \mathrm{RMSE} = \sqrt{\tfrac{1}{N}\sum_{i=1}^N\big(y^{\text{pred}}_i - y^{\text{true}}_i\big)^2},\quad \mathrm{RelErr} = \frac{\big\|y^{\text{pred}} - y^{\text{true}}\big\|}{\big\|y^{\text{true}}\big\|}
  $$
- **图像输出**：
  - `nonlinear_2d_panel.png`：包含真实场及三种方法重构结果的 2x2 对比图。
  - `nonlinear_methods_comparison.png`：三种方法的 RMSE/RelErr 及计算耗时柱状图。

## 4. 推荐命令与调参
- **标准测试**（少量测点验证 NUTS 收敛性）：
  ```bash
  python src\reconstruct\HMC_Laplace_Varational.py --grid_nx 80 --grid_ny 80 --num_rbf 24 --num_obs 80 --obs_noise 0.02 --lambda_l1 0.5 --nuts_samples 2000 --nuts_burn 1000 --nuts_max_depth 10 --nuts_step_size 0.0015
  ```
- **调参建议**：
  - **NUTS**：若接受率低（<0.6），减小 `nuts_step_size`；若运行慢，减小 `nuts_max_depth` 或 `num_rbf`。
  - **VI**：若精度差，尝试增大 `vi_iters` 或减小 `vi_lr`；增加 `vi_mc` 可减小梯度方差。
  - **Laplace**：若 Hessian 估计不稳定，可调整差分步长 `h` 或增加 `lambda_l1` 增强正则化。

## 5. 结果分析预期
- **精度对比**：在充分收敛的情况下，NUTS（作为“真”后验采样）通常能达到最高精度，特别是在非高斯后验（由 tanh 非线性引入）的情况下。
- **Laplace**：计算最快，但在非高斯性强时（如 tanh 饱和区），高斯近似可能偏差较大。
- **VI**：计算速度中等，但由于均值场假设（忽略变量间相关性），往往会低估后验方差，且可能陷入局部最优。
