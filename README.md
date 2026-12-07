# PCA 主成分分析：从数学原理到代码实现

基于《机器学习实战》第 13 章（Peter Harrington）的 PCA 实现，使用 Python 3 + NumPy，并在两份数据上做了实验：

- `testSet.txt`：1000 个二维样本，演示降到 1 维后的投影与重构；
- `secom.data`：半导体制造数据（1567 个样本 × 590 个特征），演示方差百分比与主成分个数的关系。

## 目录

```
.
├── pca.py            # PCA 核心实现（loadDataSet / pca / replaceNanWithMean）
├── run_pca.py        # testSet.txt：降维 + 原始/重构对比图
├── run_secom.py      # secom.data：前 20 个主成分方差百分比图
├── testSet.txt
├── secom.data
├── images/           # 生成的图
└── requirements.txt
```

## 运行

```bash
pip install -r requirements.txt
python run_pca.py     # 生成 images/pca_testSet.png
python run_secom.py   # 生成 images/pca_secom.png
```

## 实验结果

### 1. testSet.txt：2 维 → 1 维

![testSet](images/pca_testSet.png)

左图为原始数据；右图红点是只保留第一主成分后的重构结果。所有红点落在同一条直线上，这条线过均值点、方向为第一主成分 $`\mathbf v_1`$，原始点（三角）分布在它两侧，偏离部分就是被舍弃的第二主成分上的信息。

### 2. secom.data：方差百分比与主成分个数

![secom](images/pca_secom.png)

| 主成分 | 方差占比 |
|---|---|
| 第 1 个 | 59.25% |
| 第 2 个 | 24.12% |
| 第 3 个 | 9.15% |
| 第 4 个 | 2.30% |
| 第 5 个 | 1.46% |
| 第 6 个起 | 每个均小于 1% |

前 6 个主成分累计 96.81%，前 20 个累计 99.27%。590 维的数据可以压缩到 6 维左右而几乎不损失信息。

---

# 数学原理

## 1. 问题与思路

给定 $`n`$ 个 $`d`$ 维样本 $`\mathbf x_1,\dots,\mathbf x_n\in\mathbb R^d`$，希望找到 $`k<d`$ 个相互正交的方向，把数据投影上去后**保留尽可能多的信息**。PCA 把"信息"定义为**方差**：方差越大，数据在该方向上区分度越高。

等价地，PCA 也是在所有 $`k`$ 维线性子空间中，选出**重构误差（点到子空间的距离平方和）最小**的那一个。本文第 6 节证明这两个视角是同一件事。

## 2. 第一步：去均值（中心化）

$$
\boldsymbol\mu=\frac1n\sum_{i=1}^n\mathbf x_i,\qquad
\tilde{\mathbf x}_i=\mathbf x_i-\boldsymbol\mu
$$

方差和协方差是围绕均值定义的，中心化后可以把数据云的中心移到原点，后面的公式会简洁很多。对应代码：`meanRemoved = dataMat - meanVals`。

## 3. 第二步：协方差矩阵

设 $`X\in\mathbb R^{n\times d}`$ 为去均值后的数据矩阵（每行一个样本）。

**方差**与**协方差**的定义：

$$
\mathrm{Var}(x)=\frac1{n-1}\sum_{i=1}^n(x_i-\bar x)^2,\qquad
\mathrm{Cov}(x,y)=\frac1{n-1}\sum_{i=1}^n(x_i-\bar x)(y_i-\bar y)
$$

除以 $`n-1`$（贝塞尔校正）是因为用样本均值代替真实均值会让平方和系统性偏小，除以 $`n-1`$ 得到无偏估计；`numpy.cov` 默认如此。

把所有特征两两的协方差排成矩阵：

$$
C=\frac1{n-1}X^\top X\in\mathbb R^{d\times d},\qquad
C_{ij}=\mathrm{Cov}(\text{特征}_i,\text{特征}_j)
$$

$`C`$ 的性质：

- **对称**：$`C^\top=C`$；
- **半正定**：对任意 $`\mathbf w`$，$`\mathbf w^\top C\mathbf w=\frac1{n-1}\Vert X\mathbf w\Vert^2\ge0`$。

因此 $`C`$ 的特征值都是非负实数，特征向量可以取成两两正交（谱定理）。对应代码：`covMat = cov(meanRemoved, rowvar=0)`。

## 4. 第三步：为什么主成分是协方差矩阵的特征向量

### 4.1 投影后的方差

取单位向量 $`\mathbf w`$（$`\mathbf w^\top\mathbf w=1`$），样本投影为标量 $`z_i=\mathbf w^\top\tilde{\mathbf x}_i`$。去均值后 $`\bar z=0`$，所以

$$
\mathrm{Var}(z)=\frac1{n-1}\sum_i z_i^2
=\frac1{n-1}\sum_i(\mathbf w^\top\tilde{\mathbf x}_i)(\tilde{\mathbf x}_i^\top\mathbf w)
=\mathbf w^\top\Big[\frac1{n-1}\sum_i\tilde{\mathbf x}_i\tilde{\mathbf x}_i^\top\Big]\mathbf w
=\mathbf w^\top C\,\mathbf w
$$

### 4.2 约束优化与拉格朗日乘子法

$$
\max_{\mathbf w}\ \mathbf w^\top C\mathbf w\qquad\text{s.t.}\ \mathbf w^\top\mathbf w=1
$$

约束必不可少，否则放大 $`\mathbf w`$ 的长度就能让方差任意大，而我们只关心方向。

构造拉格朗日函数：

$$
\mathcal L(\mathbf w,\lambda)=\mathbf w^\top C\mathbf w-\lambda(\mathbf w^\top\mathbf w-1)
$$

用矩阵求导公式（$`C`$ 对称）$`\partial(\mathbf w^\top C\mathbf w)/\partial\mathbf w=2C\mathbf w`$，$`\partial(\mathbf w^\top\mathbf w)/\partial\mathbf w=2\mathbf w`$：

$$
\frac{\partial\mathcal L}{\partial\mathbf w}=2C\mathbf w-2\lambda\mathbf w=0
\ \Longrightarrow\
\boxed{C\mathbf w=\lambda\mathbf w}
$$

即极值点处的 $`\mathbf w`$ 必须是 $`C`$ 的**特征向量**，$`\lambda`$ 是对应的特征值。把它代回目标函数：

$$
\mathbf w^\top C\mathbf w=\mathbf w^\top(\lambda\mathbf w)=\lambda\,\mathbf w^\top\mathbf w=\lambda
$$

**投影方差恰好等于特征值**，所以应选最大的特征值。

### 4.3 谱分解验证全局最大

$`C`$ 对称，可写成 $`C=\sum_{i=1}^d\lambda_i\mathbf v_i\mathbf v_i^\top`$（$`\lambda_1\ge\dots\ge\lambda_d\ge0`$，$`\mathbf v_i`$ 为标准正交基）。任意单位向量 $`\mathbf w=\sum_i a_i\mathbf v_i`$，$`\sum a_i^2=1`$，则

$$
\mathbf w^\top C\mathbf w=\sum_i\lambda_i a_i^2\le\lambda_1\sum_i a_i^2=\lambda_1
$$

当 $`a_1=1`$、其余为 0 时取等号，即 $`\mathbf w=\mathbf v_1`$。

### 4.4 后续主成分

第 2 主成分是在 $`\mathbf w^\top\mathbf v_1=0`$ 的约束下再最大化方差。同样的推导（此时 $`a_1=0`$）给出最大值 $`\lambda_2`$，对应 $`\mathbf v_2`$；依此类推。所以：

> 第 $`j`$ 个主成分 = 协方差矩阵第 $`j`$ 大特征值对应的单位特征向量，其方差 = $`\lambda_j`$。

### 4.5 特征方程为什么是 $`\det(C-\lambda I)=0`$

$`C\mathbf v=\lambda\mathbf v\Leftrightarrow(C-\lambda I)\mathbf v=0`$。这是齐次线性方程组，若 $`C-\lambda I`$ 可逆则只有零解 $`\mathbf v=0`$；要有**非零**解，$`C-\lambda I`$ 必须奇异，即

$$
\det(C-\lambda I)=0
$$

对应代码：`eigVals, eigVects = linalg.eig(mat(covMat))`。

## 5. 第四、五步：选前 $`k`$ 个并降维

按特征值从大到小排序（代码中 `argsort` 是升序，故用反向切片 `[:-(topNfeat+1):-1]`），取前 $`k`$ 个特征向量组成投影矩阵

$$
W=[\mathbf v_1,\dots,\mathbf v_k]\in\mathbb R^{d\times k}
$$

低维表示：

$$
Z=XW\in\mathbb R^{n\times k},\qquad z_{ij}=\mathbf v_j^\top\tilde{\mathbf x}_i
$$

对应代码：`lowDDataMat = meanRemoved * redEigVects`。

## 6. 第六步：重构与误差

因 $`W^\top W=I_k`$，反向映射就是乘 $`W^\top`$：

$$
\hat X=ZW^\top+\boldsymbol\mu
$$

对应代码：`reconMat = (lowDDataMat * redEigVects.T) + meanVals`。

重构点的形式是 $`\hat{\mathbf x}=\boldsymbol\mu+\sum_{j\le k}z_j\mathbf v_j`$。当 $`k=1`$ 时就是参数方程 $`\boldsymbol\mu+z\mathbf v_1`$，所以重构点全部落在"过均值、方向为 $`\mathbf v_1`$"的直线上，斜率为 $`v_{1,y}/v_{1,x}`$。

### 6.1 重构误差等于被丢掉的特征值之和

1. **展开到完整基**：$`\mathbf v_1,\dots,\mathbf v_d`$ 是 $`\mathbb R^d`$ 的标准正交基，任意向量可唯一写成
   $`\tilde{\mathbf x}=\sum_{i=1}^d c_i\mathbf v_i`$。两边左乘 $`\mathbf v_j^\top`$，由 $`\mathbf v_j^\top\mathbf v_i=\delta_{ij}`$ 得 $`c_j=\mathbf v_j^\top\tilde{\mathbf x}=z_j`$，故

   $$\tilde{\mathbf x}=\sum_{i=1}^d z_i\mathbf v_i$$

   这一步只是换基，没有任何近似。

2. **只保留前 $`k`$ 项**：$`\hat{\mathbf x}-\boldsymbol\mu=\sum_{i=1}^k z_i\mathbf v_i`$。

3. **误差向量**就是被丢掉的项：$`\mathbf e=\sum_{i=k+1}^d z_i\mathbf v_i`$。

4. **误差平方长度**：

   $$
   \Vert\mathbf e\Vert^2=\mathbf e^\top\mathbf e=\sum_{i=k+1}^d\sum_{j=k+1}^d z_iz_j\,\mathbf v_i^\top\mathbf v_j=\sum_{i=k+1}^d z_i^2
   $$

   因为 $`\mathbf v_i^\top\mathbf v_j`$ 在 $`i=j`$ 时为 1，$`i\ne j`$ 时为 0，交叉项全部消失（高维勾股定理）。

5. **对样本取平均**：

   $$
   \frac1{n-1}\sum_{s=1}^n\Vert\mathbf e_s\Vert^2=\sum_{i=k+1}^d\Big[\frac1{n-1}\sum_s z_{si}^2\Big]=\sum_{i=k+1}^d\lambda_i
   $$

   方括号正是第 $`i`$ 个主成分上的投影方差，由 4.2 节它等于 $`\lambda_i`$。

$$
\boxed{\text{平均重构误差}=\sum_{i=k+1}^d\lambda_i}
$$

这说明"最大化保留方差"与"最小化重构误差"是同一件事：总方差 $`\sum_i\lambda_i=\mathrm{tr}(C)`$ 固定，保留的越多丢掉的就越少。

### 6.2 方差百分比

$$
\text{前 }k\text{ 个主成分的累计方差占比}=\frac{\sum_{i=1}^k\lambda_i}{\sum_{i=1}^d\lambda_i}
$$

这就是 `run_secom.py` 画的"方差百分比 vs 主成分序号"曲线，用来决定 $`k`$：曲线出现明显拐点（"碎石图"的肘部）之后，后面的成分贡献很小，可以舍弃。

## 7. 手算示例

数据：4 个样本、2 个特征

| 样本 | x | y |
|---|---|---|
| 1 | 2 | 1 |
| 2 | 4 | 3 |
| 3 | 6 | 5 |
| 4 | 8 | 7 |

这些点恰好落在直线 $`y=x-1`$ 上。

**去均值**：$`\boldsymbol\mu=(5,4)`$，$`X=[(-3,-3),(-1,-1),(1,1),(3,3)]`$。

**协方差矩阵**：

$$
X^\top X=\begin{pmatrix}20&20\\20&20\end{pmatrix},\qquad
C=\frac13X^\top X=\frac{20}{3}\begin{pmatrix}1&1\\1&1\end{pmatrix}
$$

**特征分解**：记 $`a=20/3`$，

$$
\det(C-\lambda I)=(a-\lambda)^2-a^2=\lambda(\lambda-2a)=0
\ \Rightarrow\ \lambda_1=\tfrac{40}{3},\ \lambda_2=0
$$

- $`\lambda_1`$：解 $`(C-\lambda_1I)\mathbf v=0`$ 得 $`\mathbf v_1=(1,1)/\sqrt2`$；
- $`\lambda_2`$：得 $`\mathbf v_2=(1,-1)/\sqrt2`$。

**与 4.2 节对照**：取 $`\mathbf w=(\cos\theta,\sin\theta)^\top`$，

$$
\mathbf w^\top C\mathbf w=a(\cos\theta+\sin\theta)^2=a(1+\sin2\theta)
$$

$`\theta=45^\circ`$ 时取最大值 $`2a=40/3=\lambda_1`$；$`\theta=135^\circ`$ 时取最小值 $`0=\lambda_2`$，两者互相垂直。

**降到 1 维**：$`W=\mathbf v_1`$，$`Z=XW=(-6,-2,2,6)/\sqrt2\approx(-4.24,-1.41,1.41,4.24)`$。

**重构**：第 1 个样本 $`-4.24\cdot(1,1)/\sqrt2=(-3,-3)`$，加 $`\boldsymbol\mu`$ 得 $`(2,1)`$，完全还原。因为每个样本在 $`\mathbf v_2`$ 上的坐标 $`z_2=0`$，被丢掉方向上没有方差，$`\lambda_2=0`$，所以重构误差 $`=\lambda_2=0`$。

## 8. 与 SVD 的等价关系

对去均值数据矩阵做奇异值分解 $`X=U\Sigma V^\top`$，则

$$
C=\frac{1}{n-1}X^\top X=V\,\frac{\Sigma^2}{n-1}\,V^\top
$$

因此 $`V`$ 的列就是主成分方向，$`\lambda_i=\sigma_i^2/(n-1)`$。实践中 SVD 不需要显式构造 $`C`$，数值上更稳定，`sklearn.decomposition.PCA` 即采用这种做法。

## 9. 代码对应关系

| 数学步骤 | `pca.py` 中的代码 |
|---|---|
| 去均值 | `meanRemoved = dataMat - meanVals` |
| 协方差矩阵 $`C`$ | `covMat = cov(meanRemoved, rowvar=0)` |
| 特征分解 $`C\mathbf v=\lambda\mathbf v`$ | `eigVals, eigVects = linalg.eig(mat(covMat))` |
| 特征值降序排序、取前 $`k`$ | `argsort` + `eigValInd[:-(topNfeat+1):-1]` |
| 投影矩阵 $`W`$ | `redEigVects = eigVects[:, eigValInd]` |
| 降维 $`Z=XW`$ | `lowDDataMat = meanRemoved * redEigVects` |
| 重构 $`\hat X=ZW^\top+\boldsymbol\mu`$ | `reconMat = lowDDataMat * redEigVects.T + meanVals` |

`replaceNanWithMean()` 用于 SECOM：该数据含大量缺失值（NaN），逐列用该列非缺失值的均值填充，再做 PCA。

## 10. 使用与局限

- **特征尺度**：PCA 对量纲敏感，方差大的特征会主导主成分。特征量纲差异大时应先标准化（对应用相关系数矩阵做分解）。本项目沿用书中做法，未标准化。
- **线性假设**：PCA 只能找线性子空间，非线性结构需用核 PCA、流形学习等方法。
- **方差 ≠ 判别性**：方差大的方向不一定对分类最有用（有监督时可考虑 LDA）。
- **`eig` vs `eigh`**：$`C`$ 对称，使用 `numpy.linalg.eigh` 可保证特征值为实数、特征向量正交且更稳定。`run_secom.py` 用了 `eigvalsh`。
- **NumPy 版本**：NumPy 2.0 移除了 `numpy.mat`，`pca.py` 中以 `asmatrix` 别名兼容。

## 参考

- Peter Harrington,《机器学习实战》（Machine Learning in Action）第 13 章
- 数据来源：[UCI SECOM Data Set](https://archive.ics.uci.edu/dataset/179/secom)
