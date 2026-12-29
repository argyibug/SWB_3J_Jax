# 27-Site 3J Kagome 反铁磁体 Schwinger Boson 计算程序 (`3Jkagome_jax_v00`)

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
- **四种统一物理归一化光谱与 $1/N$ 修正模式（`--mode` / `--energy_1overN`）**：
  - `zero_temp`（默认）：零温鞍点 + 零温 SP 动态结构因子 $S_{\mathrm{tot}}(\mathbf{q},\omega) = 3 S^{zz}(\mathbf{q},\omega)$。
  - `finite_temp`：有限温鞍点（$\coth(\beta\varepsilon/2)$）+ 有限温 SP 光谱与无奇点静态结构因子。
  - `--energy_1overN`（`fluctuation_1overN_jax.py`）：216 键模（$A+B$）虚频松原积分 $1/N$ 高斯涨落基态能量修正 $\varepsilon_{0,\mathrm{reg}}^{(1)}$。
  - `gaussian_108`（`symmetry_breaking_108_jax.py`）：$108\times 108$ 双倍 Nambu 基 + 钉扎场 $h = 1/N_s$ 对称破缺全 243 场 $1/N$ 高斯 RPA 动力学谱（同时输出 $S^{xx}, S^{yy}, S^{zz}, S_{\mathrm{tot}}$ 与电荷抵消校验；注：$h=0$ 严格 $\mathrm{SU}(2)$ 对称态下由 Wigner–Eckart 定理一圈 RPA 气泡严格为零）。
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

# 4. 计算单点鞍点 + 216 键模 1/N 高斯涨落能量修正
/home/argyibug/anaconda3/bin/python run_swb_calculation_jax.py \
    --L1 4 --J1 1.0 --J2 0.3 --Jh 1.0 --S 0.5 --ansatz auto --energy_1overN

# 5. 开启 108x108 对称破缺 (h=1/N_s) 全 243 场 1/N 高斯 RPA 涨落修正谱
/home/argyibug/anaconda3/bin/python run_spectra_calculation_jax.py \
    --L1 3 --J1 1.0 --J2 0.3 --Jh 1.0 --mode gaussian_108 --path H0 --n_k 12 --domega 0.03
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

### 3.1 MPI 并行扫描（多进程分摊参数点）
```bash
# 10 个 MPI rank 并行扫描 J2：按静态步长轮询将参数点均匀分摊到各 rank
mpiexec -n 10 python run_swb_calculation_jax.py --L1 4 --J1 1.0 --scan_J2 0.2,0.4,0.6,0.8,0.9,1.0

# 二维 (J1 x J2) 扫描同样支持 MPI（可加 --resume 跳过已有收敛单点实现断点续算；
# 可加 --energy_1overN --n_quad 24 为每个格点的选定鞍点附加计算 216 键模 1/N 能量修正）
mpiexec -n 10 python run_swb_calculation_jax.py --L1 4 --scan_J1 0.6,0.8,1.0 --scan_J2 0.2,0.4,0.6,0.8

# 复用已有鞍点文件，仅补算 1/N 高斯涨落能（无需重解鞍点）
mpiexec -n 10 python run_swb_calculation_jax.py --L1 4 --scan_J1 0.6,0.8,1.0 --scan_J2 0.2,0.4,0.6,0.8 --resume --energy_1overN
```
说明：`mpi4py` 为可选依赖，未安装或单进程直接运行时自动退化为原有串行行为。MPI 模式下 `--device auto` 自动使用 CPU，并将每个 rank 的 BLAS/XLA 线程限制为 1 以避免多进程线程超订；各 rank 只写各自参数点的 `results/swb_3Jkag27_*.npz/.dat`（含收敛诊断 `converged/field_err/density_err/n_iter` 及开启 `--energy_1overN` 时的 `eps1_216_raw/eps1_216_reg/energy_total_1overN`），完成后由 rank 0 汇总写出 `results/phase_scan*.npz/.png`，2D `auto` 扫描同时写出配套的 `results/ansatz_candidates_*.npz`。

### 3.1.1 最低能量 Ansatz 相图绘制
```bash
# 从 2D 扫描结果绘制离散相图（自动读取同目录 ansatz_candidates_*.npz 应用 sqrt3/order13 简并优先规则）
python plot_phase_diagram.py results/phase_scan2d_Jh1_S0.5_L4.npz
make phase-diagram L1=4 Jh=1.0 S=0.5 TIE_TOL=1e-5
```
说明：高密网格（超过 20×20）自动关闭格点内文字标注并自动抽稀坐标刻度；可用 `--annotate` / `--no-annotate` 覆盖，或设 `--tie-tol 0` 关闭简并改判规则。

### 3.2 Makefile 一键运行与 nohup 后台提交（服务器/本地）
`Makefile` 把常用参数、MPI 扫描和 nohup 后台运行封装成目标；默认 `NP=10`，本地可用 `NP=1 make ...` 关闭 MPI。扫描目标在 `NP>1` 时自动使用 `mpiexec -n NP`。所有后台任务的日志、PID 与展开命令分别写入 `logs/<目标>_<时间戳>.log/.pid/.cmd`。

```bash
# 查看帮助与本次展开后的完整命令
make help
make show-config

# 前台运行：单点 / 1D 扫描 / 2D 扫描
make single L1=4 J1=1.0 J2=0.4 Jh=1.0 S=0.5
make scan1d NP=10 L1=4 J1=1.0 SCAN_PARAM=J2 SCAN_VALUES=0.2,0.4,0.6,0.8,0.9,1.0
make scan2d NP=10 L1=4 SCAN_J1=0.6,0.8,1.0 SCAN_J2=0.2,0.4,0.6,0.8

# nohup 后台运行（本地或服务器 ssh 登录后均可；目标内自动 cd 到项目目录）
make nohup-scan2d NP=10 L1=4 SCAN_J1=0.6,0.8,1.0 SCAN_J2=0.2,0.4,0.6,0.8
make nohup-single L1=4 J1=1.0 J2=0.4
make nohup-energy1overN L1=4 J1=1.0 J2=0.3
make nohup-spectra L1=4 J1=1.0 J2=0.4 SPECTRA_PATH=H0 STATIC_2D=1
make nohup-gaussian108 L1=3 J1=1.0 J2=0.3

# 查看后台进程与日志
make status
tail -f logs/scan2d_*.log
```

常用覆盖变量：`PYTHON`、`MPIEXEC`、`NP`、`L1/J1/J2/Jh/S`、`MODE`、`BETA`、`ANSATZ`、`MIXING`、`ANDERSON`、`TOL`、`MAX_ITER`、`DEVICE`、`SCAN_PARAM`、`SCAN_VALUES`、`SCAN_J1`、`SCAN_J2`、`RESUME`、`ENERGY_1OVERN`、`N_QUAD`、`SPECTRA_PATH`、`H_FIELD`、`STATIC_2D`、`PHASE_NPZ`、`TIE_TOL`、`NO_ANNOTATE`。`make gaussian108` 与 `make nohup-gaussian108` 固定使用 `gaussian_108` 模式；若使用 Slurm，可在 sbatch 脚本中调用上面前台 `make` 命令。

CPU 使用说明：`nohup-scan1d` / `nohup-scan2d` 默认 `NP=10`，即启动 10 个 MPI rank；在 MPI 模式下脚本会把每个 rank 的 OMP/MKL/OPENBLAS/XLA 线程数限制为 1，因此约使用 10 个 CPU 核心（可用 `NP=64 make nohup-scan2d ...` 调整）。`nohup-single`、`nohup-spectra`、`nohup-energy1overN`、`nohup-gaussian108` 为单进程目标，不经过 `mpiexec`；`DEVICE=auto` 时若有 GPU 则使用 GPU，纯 CPU 时由 JAX 自行决定线程数。

Slurm 分区预设：原 `makefile_QMC` 中注释的服务器选项已作为 `SLURM_PRESET` 保留，适用于 `sbatch-scan1d` / `sbatch-scan2d`：

```bash
# amd 分区（原注释: -N 1 -n 64 --partition=amd --qos=long --constraint=CPU_SKU:7842 --time=7-）
make sbatch-scan2d SLURM_PRESET=amd NP=64 SCAN_J1=0.6,0.8,1.0 SCAN_J2=0.2,0.4,0.6,0.8
# pluto/charon/neptune 分区（原注释: -N 1 -n 32 --partition=pluto,charon,neptune）
make sbatch-scan2d SLURM_PRESET=pluto NP=32 SCAN_J1=0.6,0.8,1.0 SCAN_J2=0.2,0.4,0.6,0.8
# th_mt_long 分区（原注释: -N 10 -p th_mt_long）
make sbatch-scan2d SLURM_PRESET=th_mt_long
# 也可用 th_mt / th_ft，或直接覆盖 SLURM_PARTITION / SLURM_QOS / SLURM_CONSTRAINT / SLURM_TIME / SLURM_NODES
# 只生成脚本并打印提交命令（不真正提交）可加 SBATCH=echo
```

`SLURM_PRESET` 只决定 `#SBATCH` 分区等选项，实际 MPI rank 数由 `NP` 控制，默认与 `#SBATCH --ntasks` 相同；提交前可用 `make -n sbatch-scan2d ...` 检查。

### 3.3 blackbody 服务器环境 (`python/3.13_GPU`) 与网格扫描
`Makefile` 会按主机名自动选择运行环境（`SWB_SITE=auto`）：在 `blackbody2` / `bh*` / `cn*` 节点上自动使用 `PYTHON=python3`、`MPIEXEC=mpiexec`、`PYTHON_MODULE=python/3.13_GPU`，并在前台、nohup 和 sbatch 命令中自动执行 `source /etc/profile` 与 `module load python/3.13_GPU`；本地仍使用原来的 anaconda 路径。也可显式覆盖：`SWB_SITE=local` / `SWB_SITE=blackbody`、`PYTHON=...`、`MPIEXEC=...`、`PYTHON_MODULE=...`。

blackbody 上 `python/3.13_GPU` 提供 Python 3.13.3、JAX 0.5.3（2 张 Tesla V100，JAX 识别 CUDA 设备）、NumPy 2.3.3、SciPy 1.16.2、mpi4py 4.1.0、Matplotlib 3.10.6、seaborn 0.13.2。注意该 module 只有 `python3` 没有 `python`，Makefile 已自动处理。MPI 扫描在 `DEVICE=auto` 下会自动退化为 CPU；需要 GPU 的单点计算可用 `DEVICE=gpu`。`requirements.txt` 中的 `nlopt` 在当前核心代码中未使用，module 中缺失不影响运行。

扫描范围变量 `SCAN_VALUES`、`SCAN_J1`、`SCAN_J2` 支持逗号列表或 `start:stop:num` 格式，其中 `num` 是**点数**（`np.linspace`）。例如 `0.1` 到 `1.0`、步长 `0.01` 共 91 个点，写作：

```text
0.1:1.0:91
```

blackbody 上 `pluto` 分区运行 `J1,J2 = 0.1..1.0 (step 0.01)` 的 2D 网格扫描（91 x 91 = 8281 个点）：

```bash
make sbatch-scan2d SLURM_PRESET=pluto NP=32 L1=4 \
  SCAN_J1=0.1:1.0:91 SCAN_J2=0.1:1.0:91
```

只扫描一个方向（1D）则用：

```bash
make sbatch-scan1d SLURM_PRESET=pluto NP=32 L1=4 \
  SCAN_PARAM=J2 SCAN_VALUES=0.1:1.0:91
```

提交前可用 `SBATCH=echo make sbatch-scan2d ...` 只生成脚本并预览；该网格点数很大，建议先用小范围或 `L1=1/2` 测试，并确认 `make show-config` 输出 `SWB_SITE = blackbody`、`MODULE = python/3.13_GPU`。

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
3Jkagome_jax_v00/
├── unit_vector.in                   # 27-site 超胞基矢 A1=(6,0), A2=(-3, 3*sqrt(3))
├── cellspin.in                      # 27 个格点分数坐标 (1..18 六角环, 19..27 桥接点)
├── bond.log                         # 自动生成并校验的 54 条最近邻键表 (18 J1, 18 J2, 18 Jh)
├── IO.py                            # 27-site 3J 键表构建、无损 .npz/.dat 鞍点读写与键型检查图
├── lattice_utils.py                 # 倒空间基矢、H0/MK/extended 路径、三重 BZ 与 K1/K2/M1/M2 坐标
├── Hamiltonian_jax.py               # 向量化 54×54 SU(2) 守恒 BdG 哈密顿量构建 (DM = 0)
├── bogoliubov_transform_jax.py      # 54×54 Colpa 准幺正变换、零/有限温自洽求和与 27×27 解析 Hessian
├── saddle_point_optimization_jax.py # 流形牛顿 λ 求解器 + Anderson 加速 + 多 ansatz 竞争
├── fluctuation_1overN_jax.py        # 216 键模虚频松原积分 1/N 高斯涨落能量修正
├── symmetry_breaking_108_jax.py     # 108×108 双倍 Nambu (h>0) 对称破缺求解与全 243 场 1/N RPA
├── spectral_calculation_jax.py      # 静态 S(q)、零/有限温 SP 动态谱与稀疏顶点/电荷校验
├── visualization.py                 # 27 带色散、动态热力图、2D S(k)+三重 BZ 及 1D/2D 相图绘制
├── run_swb_calculation_jax.py       # 鞍点计算、--energy_1overN 及 1D/2D MPI 相变扫描主入口
├── run_spectra_calculation_jax.py   # 色散、动态光谱 (含 gaussian_108) 与 2D 静态结构因子主入口
├── plot_phase_diagram.py            # 从 2D 扫描 npz 绘制最低能量 ansatz 离散相图（含简并改判）
├── plot_spectral_analysis.py        # 已保存光谱数据后处理与单点频谱绘图
├── test.py                          # 9 项物理与数值自检验证套件（含 1/N 涨落能与 108×108 RPA）
├── Makefile                         # 参数化一键运行 / MPI 扫描 / nohup 后台与 Slurm 提交
├── makefile_QMC                     # 旧版 Fortran QMC 运行脚本（历史保留）
└── README.md                        # 本文档
```
