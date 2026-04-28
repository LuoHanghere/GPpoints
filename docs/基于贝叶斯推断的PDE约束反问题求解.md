

# 基于贝叶斯推断的PDE约束反问题求解

## 1. 问题描述
考虑物理场反演问题： 
- **状态变量先验**：解场向量 $\mathbf{u} \sim \mathcal{N}(\mathbf{u}_0, \Gamma_u)$
- **源项先验**：$\mathbf{b} \sim \mathcal{N}(\mathbf{0}, \Gamma_b)$ 
- **观测模型**：$\mathbf{y} = P\mathbf{u} + \varepsilon$, $\varepsilon \sim \mathcal{N}(\mathbf{0}, \Gamma_\varepsilon)$
- **刚性约束**：$G\mathbf{u} = \mathbf{b}$

## 2. 贝叶斯建模

### 2.1 联合概率分布
$$
p(\mathbf{u}, \mathbf{b} | \mathbf{y}) \propto \underbrace{p(\mathbf{y}|\mathbf{u})}_{似然项} \cdot \underbrace{p(\mathbf{u})}_{解场先验} \cdot \underbrace{p(\mathbf{b})}_{源项先验} \cdot \underbrace{\delta(G\mathbf{u} - \mathbf{b})}_{PDE约束}
$$

### 2.2 各分量定义
| 项       | 数学表达                                                     | 说明                     |
| -------- | ------------------------------------------------------------ | ------------------------ |
| 似然项   | $\exp\left(-\frac{1}{2}\|P\mathbf{u}-\mathbf{y}\|_{\Gamma_\varepsilon^{-1}}^2\right)$ | 数据拟合项               |
| 解场先验 | $\exp\left(-\frac{\gamma}{2}\|\mathbf{u}-\mathbf{u}_0\|_{\Gamma_u^{-1}}^2\right)$ | 含非零均值$\mathbf{u}_0$ |
| 源项先验 | $\exp\left(-\frac{\beta}{2}\|\mathbf{b}\|_{\Gamma_b^{-1}}^2\right)$ | 零均值约束               |
| PDE约束  | $\delta(G\mathbf{u}-\mathbf{b})$                             | 硬约束                   |

## 3. 优化问题构建
负对数后验推导得到目标函数：

$$
J(\mathbf{u}, \mathbf{b}, \lambda) = \frac{1}{2} \| P\mathbf{u} - \mathbf{y} \|_{\Gamma_\varepsilon^{-1}}^2 + \frac{\gamma}{2} \| \mathbf{u} - \mathbf{u}_0 \|_{\Gamma_u^{-1}}^2 + \lambda^\top (G\mathbf{u} - \mathbf{b}) + \frac{\beta}{2} \| \mathbf{b} \|_{\Gamma_b^{-1}}^2
$$

## 4. 最优性条件

### 4.1 梯度方程
1. **解场梯度**：
   $$\frac{\partial J}{\partial \mathbf{u}} = P^\top \Gamma_\varepsilon^{-1}(P\mathbf{u}-\mathbf{y}) + \gamma \Gamma_u^{-1}(\mathbf{u}-\mathbf{u}_0) + G^\top \lambda$$

2. **源项梯度**：
   $$\frac{\partial J}{\partial \mathbf{b}} = -\lambda + \beta \Gamma_b^{-1}\mathbf{b}$$

3. **乘子梯度**：
   $$\frac{\partial J}{\partial \lambda} = G\mathbf{u} - \mathbf{b}$$

### 4.2 线性系统
$$
\begin{pmatrix}
P^\top \Gamma_\varepsilon^{-1}P + \gamma \Gamma_u^{-1} & 0 & G^\top \\
0 & \beta \Gamma_b^{-1} & -I \\
G & -I & 0
\end{pmatrix}
\begin{pmatrix}
\mathbf{u} \\
\mathbf{b} \\
\lambda
\end{pmatrix}
= 
\begin{pmatrix}
P^\top \Gamma_\varepsilon^{-1}\mathbf{y} + \gamma \Gamma_u^{-1}\mathbf{u}_0 \\
0 \\
0
\end{pmatrix}
$$

## 5. 方法特性

### 优势分析
- **双重正则化**：同时控制解场($\gamma$)和源项($\beta$)的正则化强度
- **物理约束保持**：通过拉格朗日乘子严格保证PDE满足
- **先验融合**：支持非零均值先验$\mathbf{u}_0$的引入

### 参数选择建议
| 参数       | 选择策略 | 影响                    |
| ---------- | -------- | ----------------------- |
| $\gamma$   | L曲线法  | 控制解场与先验的偏离    |
| $\beta$    | 交叉验证 | 平衡源项稀疏性与PDE残差 |
| $\Gamma_u$ | 高斯过程 | 编码空间相关性          |

## 6. 应用案例
### 典型应用场景
1. **地球物理反演**
   - $\mathbf{u}_0$：初始地层模型
   - $\Gamma_b$：异常体稀疏先验

2. **医学影像重建**
   - $\Gamma_u$：组织特性空间相关性
   - PDE约束：扩散方程

3. **结构损伤识别**
   - $\mathbf{b}$：损伤诱导的等效力
   - $\Gamma_\varepsilon$：传感器噪声特性

## 附录：符号说明
| 符号            | 含义             |
| --------------- | ---------------- |
| $\Gamma_u^{-1}$ | 解场逆协方差矩阵 |
| $\Gamma_b^{-1}$ | 源项逆协方差矩阵 |
| $\lambda$       | 拉格朗日乘子向量 |
| $G$             | PDE微分算子矩阵  |
| $P$             | 观测算子矩阵     |

$$
p(\mathbf{u}, \mathbf{b} | \mathbf{y}) \propto \underbrace{p(\mathbf{y}|\mathbf{u})}_{似然项} \cdot \underbrace{p(\mathbf{u})}_{解场先验} \cdot \underbrace{p(\mathbf{b})}_{源项先验} \cdot \underbrace{
\exp(\lambda^T||G\mathbf{u} - \mathbf{b}||^2}_{PDE约束})
$$

