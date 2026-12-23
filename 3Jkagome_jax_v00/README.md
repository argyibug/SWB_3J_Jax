# 27-Site 3J Kagome 反铁磁体 Schwinger Boson 计算程序 (`3Jkagome_jax_d00`)

基于 JAX（支持 CPU/GPU 加速与双精度 `float64`/`complex128`）的 **27-site 磁原胞 3J Kagome 反铁磁海森堡模型**（DM 耦合关闭，`DM = 0`）Schwinger Boson 平均场理论（SBMFT）及 $1/N$ 高斯涨落（RPA）计算程序包。

模型定义与几何严格依据：
- 论文 `2609.11745v1.pdf`：
  $$H = J_1 \sum_{\langle i,j\rangle_1} \mathbf{S}_i\cdot\mathbf{S}_j + J_2 \sum_{\langle i,j\rangle_2} \mathbf{S}_i\cdot\mathbf{S}_j + J_{\bigcirc} \sum_{\langle i,j\rangle_{\bigcirc}} \mathbf{S}_i\cdot\mathbf{S}_j$$
- 自旋波参考脚本 `kagome_test_DM_06.jl`：27-site 磁原胞基矢 $\mathbf{A}_1=(6,0),\, \mathbf{A}_2=(-3,3\sqrt{3})$、27 个格点坐标与 54 条无向最近邻键（18 条 $J_1$、18 条 $J_2$、18 条 $J_{\bigcirc}$）。

---

## 核心特性

- **完整 27-site 磁原胞 + 实验室系 $\mathrm{SU}(2)$ 守恒 $54\times 54$ BdG 框架**：
  - 无需预先假设螺旋旋转参考系，天然同时兼容 $(1/3, 1/3)$ 磁有序相（$\mathbf{K}_1 / \mathbf{K}_2$）与无序量子自旋液体相（QSL / KSL），可直接捕捉从磁有序进入无序相的能隙打开、凝聚密度衰减及静态/动态结构因子演化。
  - 为 27 个格点分配独立局域拉格朗日乘子 $\lambda_0,\dots,\lambda_{26}$，自动区分 18 个六角环格点（$\lambda_H$）与 9 个桥接格点（$\lambda_B$）的局域玻色数约束 $\langle n_i \rangle = 2S$。
  - 54 条无向最近邻键各自拥有独立的复配对场 $A_b$ 与复跃迁场 $B_b$。
- **流形牛顿（Manifold Newton）+ Anderson 加速鞍点求解器**：
  - 内层将 $\lambda = \tilde{\lambda} + c^*\mathbf{1}$ 分解，设备端 `jax.lax.while_loop` 一维二分精确收缩至 $\bar{n}=2S$ 流形，再沿精确解析 $27\times 27$ Hessian 牛顿步推进，彻底消除近无能隙边界锁死问题。
  - 外层支持 `order13`（经典共面 $(1/3,1/3)$ 构型）、`q0`（零通量对称 kagome 单态）、`sqrt3`（$\sqrt{3}\times\sqrt{3}$ 单态）与 `auto`（自动比较能量取物理基态）多初值竞争。
- **三种统一物理归一化光谱模式（`--mode`）**：
  - `zero_temp`（默认）：零温鞍点 + 零温 SP 动态结构因子 $S_{\mathrm{tot}}(\mathbf{q},\omega) = 3 S^{zz}(\mathbf{q},\omega)$。
  - `finite_temp`：有限温鞍点（$\coth(\beta\varepsilon/2)$）+ 有限温 SP 光谱与无奇点静态结构因子。
  - `gaussian`：零温 243 辅助场（$4\times 54$ 键场 + 27 局域 $\lambda_m$）稀疏顶点 $1/N$ 高斯涨落（RPA）修正，内置电荷磁化率精确抵消校验。
- **内置论文 Fig. 2 / Fig. 3 风格诊断与参数扫描**：
  - 动量路径：`H0`（默认，对应 `kagome_test_DM_06.jl` 的 `[0,0] -> [6,0]` 路径）、`MK`（`[1-(1/2)K, K]`）、`extended`（$\Gamma\text{-}M_1\text{-}K_1\text{-}\Gamma_k\text{-}K_2\text{-}M_2\text{-}\Gamma$）。
  - 2D 静态结构因子 $S(k_x/\pi, k_y/\pi)$ 自动叠加 1-site / 3-site kagome / 9-site 3J 三重布里渊区六边形及 $\mathbf{K}_1, \mathbf{K}_2, \mathbf{M}_1, \mathbf{M}_2$ 标注。

---

## 快速开始

### 常用运行命令示例（CUDA JAX Conda 环境）
> 注：推荐使用已安装 CUDA JAX 的 conda 环境（`/home/argyibug/anaconda3/bin/python`）运行。

```bash
# 1. 单点鞍点求解（27-site 超原胞，L1=6 对应 972 个自旋）
/home/argyibug/anaconda3/bin/python run_swb_calculation_jax.py \
    --L1 6 --J1 1.0 --J2 0.4 --Jh 1.0 --S 0.5 --ansatz auto --save_bond_plot

# 2. 沿 J2 扫描有序 -> 无序相变（可同时调节 --S 或 --beta）
/home/argyibug/anaconda3/bin/python run_swb_calculation_jax.py \
    --L1 6 --J1 1.0 --Jh 1.0 --S 0.5 --scan_J2 0.1,0.2,0.4,0.6,0.7,0.8,0.9,1.0

# 3. 计算色散、动态结构因子 S(q,w) 与 2D 静态结构因子 S(k)
/home/argyibug/anaconda3/bin/python run_spectra_calculation_jax.py \
    --L1 6 --J1 1.0 --J2 0.4 --Jh 1.0 --path H0 --n_k 30 --max_omega 2.5 --static_2d

# 4. 开启 243 场 1/N 高斯 RPA 涨落修正谱
/home/argyibug/anaconda3/bin/python run_spectra_calculation_jax.py \
    --L1 4 --J1 1.0 --J2 0.4 --Jh 1.0 --mode gaussian --path H0 --n_k 20 --domega 0.04
```

### 1. 运行自检验证套件
```bash
python test.py
```

### 2. 单点鞍点计算（有序相 vs 无序相）
```bash
# (1/3, 1/3) 有序相代表点 (J1=1.0, J2=0.4, Jh=1.0; L1=4 -> 27*16 = 432 格点)
python run_swb_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --Jh 1.0 --save_bond_plot

# QSL 候选相区代表点 (J1=0.5, J2=0.5 或 J1=1.0, J2=0.9)
python run_swb_calculation_jax.py --L1 4 --J1 0.5 --J2 0.5 --Jh 1.0
python run_swb_calculation_jax.py --L1 4 --J1 1.0 --J2 0.9 --Jh 1.0

# 有限温模式 (T = 0.1 Jh -> beta = 10)
python run_swb_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --mode finite_temp --beta 10
```

### 3. 扫描 $J_2$ 追踪有序相 $\to$ 无序相变化
```bash
# 固定 J1=1.0 扫描 J2 ∈ [0.2, 1.0]，输出 E/N、能隙、凝聚密度与 S(K1), S(K2), S(M1), S(M2) 曲线
python run_swb_calculation_jax.py --L1 3 --J1 1.0 --scan_J2 0.2,0.4,0.6,0.75,0.85,0.9,1.0

# 固定 J1=0.5 扫描 J2 ∈ [0.1, 1.0]
python run_swb_calculation_jax.py --L1 3 --J1 0.5 --scan_J2 0.1,0.2,0.35,0.5,0.65,0.8,1.0
```

### 4. 色散、动态光谱与 2D 静态结构因子计算
```bash
# 沿 [H, 0] 路径计算 27 条自旋子能带色散 + 动态结构因子 S(q, ω) + 2D 静态 S(k)
python run_spectra_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --path H0 --static_2d

# 沿 [1-(1/2)K, K] 路径计算
python run_spectra_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --path MK

# 243 场 1/N 高斯涨落修正光谱
python run_spectra_calculation_jax.py --L1 3 --J1 1.0 --J2 0.4 --mode gaussian --batch_size 25
```

---

## 文件结构

```text
3Jkagome_jax_d00/
├── unit_vector.in                   # 27-site 超胞基矢 A1=(6,0), A2=(-3, 3*sqrt(3))
├── cellspin.in                      # 27 个格点分数坐标 (1..18 六角环, 19..27 桥接点)
├── bond.log                         # 自动生成并校验的 54 条最近邻键表 (18 J1, 18 J2, 18 Jh)
├── IO.py                            # 27-site 3J 键表构建、无损 .npz/.dat 鞍点读写与键型检查图
├── lattice_utils.py                 # 倒空间基矢、H0/MK/extended 路径、三重 BZ 与 K1/K2/M1/M2 坐标
├── Hamiltonian_jax.py               # 向量化 54×54 SU(2) 守恒 BdG 哈密顿量构建 (DM = 0)
├── bogoliubov_transform_jax.py      # 54×54 Colpa 准幺正变换、零/有限温自洽求和与 27×27 解析 Hessian
├── saddle_point_optimization_jax.py # 流形牛顿 λ 求解器 + Anderson 加速 + 多 ansatz 竞争
├── spectral_calculation_jax.py      # 静态 S(q)、零/有限温 SP 动态谱与 243 场稀疏顶点 1/N 高斯 RPA
├── visualization.py                 # 27 带色散、动态热力图、2D S(k)+三重 BZ 及相变扫描图
├── run_swb_calculation_jax.py       # 鞍点计算与 --scan_J2 相变扫描主入口
├── run_spectra_calculation_jax.py   # 色散、动态光谱与 2D 静态结构因子主入口
├── plot_spectral_analysis.py        # 已保存光谱数据后处理与单点频谱绘图
├── test.py                          # 7 项物理与数值自检验证套件
└── README.md                        # 本文档
```
