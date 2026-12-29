"""
I/O 与晶格/键表构建模块 — 27-site 3J Kagome 反铁磁体 (DM = 0)

依据:
- 2609.11745v1.pdf: 3J kagome 反铁磁海森堡模型 H = J1 sum S_i·S_j + J2 sum S_i·S_j + J_hex sum S_i·S_j
- kagome_test_DM_06.jl: 27-site 磁原胞坐标与 54 条最近邻键定义 (DM 耦合关闭)

键型编码约定:
- 0 : J1
- 1 : J2
- 2 : Jh (即论文中的 J_hexagon / J_O)
"""

import os
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt


# ===== 模型常量 =====
N_SPIN_CELL = 27
N_BOND_CELL = 54
BOND_TYPE_MAP = {"J1": 0, "J2": 1, "Jh": 2}
BOND_TYPE_NAMES = {0: "J1", 1: "J2", 2: "Jh"}

# 27 个格点按局部环境分为两类:
# - 0..17 (1-based: 1..18): 三个 J_h 六角环上的格点 (2 Jh + 1 J1 + 1 J2)
# - 18..26 (1-based: 19..27): 桥接格点 (2 J1 + 2 J2, 无 Jh)
HEXAGON_SITE_INDICES = np.arange(0, 18, dtype=int)
BRIDGE_SITE_INDICES = np.arange(18, 27, dtype=int)

# 三个原始 kagome 子晶格分组 (0-based, 对应 kagome_test_DM_06.jl formfactors 分组)
KAGOME_SUBLATTICE_A = np.array([0, 23, 7, 25, 4, 17, 13, 11, 22], dtype=int)
KAGOME_SUBLATTICE_B = np.array([1, 6, 24, 5, 20, 14, 18, 9, 15], dtype=int)
KAGOME_SUBLATTICE_C = np.array([2, 3, 21, 12, 19, 16, 26, 10, 8], dtype=int)

# 源自 kagome_test_DM_06.jl 的 54 条无向最近邻键:
# (bond_type_str, site_i_1based, site_j_1based, [shift_A1, shift_A2])
# 其中 R_j - R_i = shift_A1 * A1 + shift_A2 * A2, 对应 Sunny Bond(i, j, [shift_A1, shift_A2, 0])
RAW_3J_KAGOME_BONDS: List[Tuple[str, int, int, Tuple[int, int]]] = [
    ("J2", 27, 1, (0, 1)),   # 1
    ("Jh", 9, 8, (0, 1)),    # 2
    ("Jh", 13, 14, (0, 0)),  # 3
    ("J2", 12, 20, (0, 0)),  # 4
    ("J1", 17, 23, (0, 0)),  # 5
    ("J1", 11, 24, (0, 1)),  # 6
    ("J1", 25, 1, (1, 0)),   # 7
    ("Jh", 1, 3, (0, 0)),    # 8
    ("Jh", 4, 5, (0, 0)),    # 9
    ("Jh", 7, 8, (0, 0)),    # 10

    ("Jh", 16, 14, (1, 0)),  # 11
    ("J1", 18, 21, (0, 0)),  # 12
    ("J2", 8, 22, (0, 0)),   # 13
    ("J2", 18, 22, (0, 0)),  # 14
    ("J2", 10, 23, (0, 0)),  # 15
    ("J1", 4, 24, (0, 0)),   # 16
    ("J1", 3, 26, (0, 0)),   # 17
    ("J2", 15, 26, (1, 0)),  # 18
    ("J2", 25, 3, (1, 0)),   # 19
    ("J1", 7, 22, (0, 0)),   # 20

    ("Jh", 1, 2, (0, 0)),    # 21
    ("J1", 27, 2, (0, 1)),   # 22
    ("Jh", 2, 4, (0, 0)),    # 23
    ("Jh", 3, 6, (0, 0)),    # 24
    ("Jh", 5, 6, (0, 0)),    # 25
    ("Jh", 11, 7, (0, 1)),   # 26
    ("Jh", 10, 12, (0, 0)),  # 27
    ("Jh", 15, 13, (1, 0)),  # 28
    ("Jh", 17, 18, (0, 0)),  # 29
    ("J1", 12, 19, (0, 0)),  # 30

    ("J2", 13, 19, (0, 0)),  # 31
    ("J1", 14, 19, (0, 0)),  # 32
    ("J2", 5, 20, (0, 0)),   # 33
    ("J1", 10, 20, (0, 0)),  # 34
    ("J2", 4, 21, (0, 0)),   # 35
    ("J1", 5, 21, (0, 0)),   # 36
    ("J2", 17, 21, (0, 0)),  # 37
    ("J2", 2, 24, (0, 0)),   # 38
    ("J2", 7, 24, (0, 0)),   # 39
    ("J2", 6, 26, (0, 0)),   # 40

    ("J1", 13, 26, (0, 0)),  # 41
    ("Jh", 9, 10, (0, 0)),   # 42
    ("Jh", 11, 12, (0, 0)),  # 43
    ("Jh", 16, 17, (0, 0)),  # 44
    ("J2", 11, 19, (0, 0)),  # 45
    ("J1", 6, 20, (0, 0)),   # 46
    ("J1", 15, 22, (0, 0)),  # 47
    ("J1", 9, 23, (0, 0)),   # 48
    ("J2", 9, 25, (0, 1)),   # 49
    ("J2", 14, 27, (0, 0)),  # 50

    ("J1", 16, 27, (1, 0)),  # 51
    ("Jh", 15, 18, (0, 0)),  # 52
    ("J2", 16, 23, (0, 0)),  # 53
    ("J1", 8, 25, (0, 0)),   # 54
]


# ===== 全局参数 =====
class GlobalParams:
    """存储全局参数的类"""
    J1: float = 1.0
    J2: float = 0.4
    Jh: float = 1.0
    J1plus: float = 1.0
    J2plus: float = 0.4
    J3plus: float = 1.0
    DM: float = 0.0
    bond_tab = None
    bond_n: int = N_BOND_CELL
    spin_n: int = N_SPIN_CELL
    unit_vectors = None
    spin_positions = None


_globals = GlobalParams()


def set_global_params(**kwargs):
    """设置全局参数"""
    for key, value in kwargs.items():
        if hasattr(_globals, key):
            setattr(_globals, key, value)
        else:
            raise ValueError(f"未知参数: {key}")


def _parse_expr_list(line: str, line_number: int) -> List[float]:
    comps = line.split()
    values = []
    for comp in comps:
        expr = comp.replace("sqrt", "np.sqrt").replace("^", "**")
        try:
            values.append(float(eval(expr, {"np": np, "__builtins__": {}})))
        except Exception as e:
            raise ValueError(f"无法解析第 {line_number} 行表达式 '{comp}': {e}") from e
    return values


def read_unit_vectors(filepath: str = "unit_vector.in") -> Tuple[int, np.ndarray]:
    """读取 27-site 超胞基矢文件 unit_vector.in。"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")

    vectors_data = []
    dimension = None
    with open(filepath, "r", encoding="utf-8") as f:
        for line_idx, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if dimension is None:
                dimension = int(line)
                continue
            vec = _parse_expr_list(line, line_idx)
            if len(vec) != dimension:
                raise ValueError(f"第 {line_idx} 行矢量维度 {len(vec)} 与声明维度 {dimension} 不匹配")
            vectors_data.append(vec)

    if dimension is None or len(vectors_data) != dimension:
        raise ValueError(f"{filepath} 中矢量数量与维度不匹配")

    return dimension, np.asarray(vectors_data, dtype=np.float64)


def read_spin_in_cell(
    dim: int = 2,
    filepath: str = "cellspin.in",
    return_fractional: bool = False,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    读取原胞自旋坐标文件 cellspin.in。

    Returns:
    --------
    (spin_cell_vectors, n_spin, spin_positions_cart)
    若 return_fractional=True，返回第 4 个元素 spin_positions_frac。
    """
    if dim <= 0:
        raise ValueError(f"dim 必须为正整数，当前值为 {dim}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")

    content_lines = []
    with open(filepath, "r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            content_lines.append(stripped)

    if len(content_lines) < dim + 1:
        raise ValueError(f"{filepath} 有效行数不足")

    spin_cell_vectors = np.asarray(
        [_parse_expr_list(content_lines[i], i + 1) for i in range(dim)],
        dtype=np.float64,
    )
    n_spin = int(content_lines[dim])
    coord_lines = content_lines[dim + 1:]
    if len(coord_lines) < n_spin:
        raise ValueError(f"{filepath} 自旋坐标行数不足: 需要 {n_spin}, 实际 {len(coord_lines)}")

    spin_positions_frac = np.asarray(
        [_parse_expr_list(coord_lines[i], dim + 2 + i) for i in range(n_spin)],
        dtype=np.float64,
    )
    spin_positions_cart = spin_positions_frac @ spin_cell_vectors

    if return_fractional:
        return spin_cell_vectors, n_spin, spin_positions_cart, spin_positions_frac
    return spin_cell_vectors, n_spin, spin_positions_cart


def gen_bond_table(
    spin_positions: np.ndarray,
    unit_vectors: np.ndarray,
    output_path: str = "bond.log",
    verbose: bool = False,
) -> Tuple[np.ndarray, int, int]:
    """
    构建并校验 27-site 3J kagome 模型的 54 条无向最近邻键表 (DM = 0)。

    输出数值矩阵列契约 (shape: (54, 7)):
      [i, j, shift_x, shift_y, real_rij_x, real_rij_y, bond_type]
      - i, j ∈ {0, ..., 26}: 0-based 原胞格点索引
      - shift_x, shift_y ∈ Z: 跨越超胞平移矢量 R_j - R_i = shift_x * A1 + shift_y * A2
      - real_rij_x, real_rij_y: 实空间键矢量 r_j + R_ij - r_i (所有键长均校验为 1.0)
      - bond_type ∈ {0: J1, 1: J2, 2: Jh}
    """
    n_spin = len(spin_positions)
    if n_spin != N_SPIN_CELL:
        raise ValueError(f"期望 27-site 原胞，但读取到 n_spin={n_spin}")

    rows = []
    for b_idx, (jtype_str, i_1b, j_1b, (sx, sy)) in enumerate(RAW_3J_KAGOME_BONDS):
        i = i_1b - 1
        j = j_1b - 1
        shift_vec = sx * unit_vectors[0] + sy * unit_vectors[1]
        rij = spin_positions[j] + shift_vec - spin_positions[i]
        dist = float(np.linalg.norm(rij))
        if abs(dist - 1.0) > 1e-6:
            raise ValueError(
                f"键 #{b_idx+1} ({jtype_str}, {i_1b}->{j_1b}, shift=({sx},{sy})) 键长异常: {dist:.8f} != 1.0"
            )
        btype = BOND_TYPE_MAP[jtype_str]
        rows.append([float(i), float(j), float(sx), float(sy), float(rij[0]), float(rij[1]), float(btype)])

    bond_array = np.asarray(rows, dtype=np.float64)
    n_bond = len(rows)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"{n_spin}\n")
        f.write(f"{n_bond}\n")
        for row in rows:
            i_int, j_int = int(row[0]), int(row[1])
            sx_int, sy_int = int(row[2]), int(row[3])
            btype_int = int(row[6])
            f.write(
                f"({i_int}, {j_int}, ({sx_int}, {sy_int}), "
                f"array([{row[4]:.12f}, {row[5]:.12f}]), {btype_int})\n"
            )

    if verbose:
        counts = {BOND_TYPE_NAMES[t]: int(np.sum(bond_array[:, 6] == t)) for t in (0, 1, 2)}
        print(f"已生成 27-site 3J kagome 键表 -> {output_path}: n_spin={n_spin}, n_bond={n_bond}, 分类={counts}")

    return bond_array, n_spin, n_bond


def read_bond_table(filepath: str = "bond.log") -> Tuple[np.ndarray, int, int]:
    """读取 bond.log 并返回纯数值矩阵 (n_bond, 7) 与 (n_spin, n_bond)。"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    if len(lines) < 2:
        raise ValueError(f"{filepath} 内容不完整")

    n_spin = int(lines[0])
    n_bond = int(lines[1])
    safe_globals = {"np": np, "array": np.array, "__builtins__": {}}

    rows = []
    for line_idx, line in enumerate(lines[2:], start=3):
        entry = eval(line, safe_globals, {})
        if len(entry) == 5:
            i, j, shift, rij, btype = entry
            rij_arr = np.asarray(rij, dtype=np.float64).reshape(-1)
            rows.append([float(i), float(j), float(shift[0]), float(shift[1]),
                         float(rij_arr[0]), float(rij_arr[1]), float(btype)])
        elif len(entry) == 7:
            rows.append([float(x) for x in entry])
        else:
            raise ValueError(f"第 {line_idx} 行键格式无效 (len={len(entry)}): {line}")

    if len(rows) != n_bond:
        raise ValueError(f"实际读取键数 {len(rows)} 与声明键数 {n_bond} 不一致")

    return np.asarray(rows, dtype=np.float64), n_spin, n_bond


def create_bond_table_file(
    unit_vector_filepath: str = "unit_vector.in",
    cellspin_filepath: str = "cellspin.in",
    output_path: str = "bond.log",
    verbose: bool = False,
) -> Tuple[np.ndarray, int, int]:
    """读取 unit_vector.in 与 cellspin.in，生成并校验 27-site 3J kagome 键表文件 bond.log。"""
    dim, unit_vectors = read_unit_vectors(filepath=unit_vector_filepath)
    _, n_spin, spin_positions = read_spin_in_cell(dim=dim, filepath=cellspin_filepath)
    bond_tab, n_spin, n_bond = gen_bond_table(
        spin_positions=spin_positions,
        unit_vectors=unit_vectors,
        output_path=output_path,
        verbose=verbose,
    )
    set_global_params(
        bond_tab=bond_tab,
        bond_n=n_bond,
        spin_n=n_spin,
        unit_vectors=unit_vectors,
        spin_positions=spin_positions,
    )
    return bond_tab, n_spin, n_bond


def convert_bond_table_to_jax_array(bond_table) -> np.ndarray:
    """确保 bond_table 为形状 (n_bond, 7) 的 float64 数值矩阵。"""
    arr = np.asarray(bond_table, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 7:
        raise ValueError(
            f"期望 bond_table 形状为 (n_bond, 7) [i, j, shift_x, shift_y, rij_x, rij_y, bond_type]，实际为 {arr.shape}"
        )
    return arr


def write_results_to_file(
    filename: str,
    A: np.ndarray,
    B: np.ndarray,
    lam: np.ndarray,
    J1: float = 1.0,
    J2: float = 0.4,
    Jh: float = 1.0,
    S: float = 0.5,
    L1: int = 4,
    mode: str = "zero_temp",
    beta: float = 100.0,
    ansatz: str = "auto",
    energy_per_site: float = 0.0,
    spinon_gap: float = 0.0,
    condensate_density: float = 0.0,
    metadata: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> str:
    """
    将 27-site 3J kagome 鞍点结果同时保存为无损 .npz 文件与可读文本摘要 (.dat)。

    若 filename 以 .npz 结尾，则主文件为 filename，摘要写入同名 .dat；
    若 filename 以 .dat 结尾，则摘要写入 filename，主数值文件写入 filename + ".npz"。
    """
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    if filename.endswith(".npz"):
        npz_path = filename
        dat_path = filename[:-4] + ".dat"
    else:
        dat_path = filename
        npz_path = filename + ".npz"

    A_arr = np.asarray(A, dtype=np.complex128)
    B_arr = np.asarray(B, dtype=np.complex128)
    lam_arr = np.asarray(lam, dtype=np.float64)

    save_dict = {
        "A": A_arr,
        "B": B_arr,
        "lam": lam_arr,
        "J1": float(J1),
        "J2": float(J2),
        "Jh": float(Jh),
        "S": float(S),
        "L1": int(L1),
        "mode": str(mode),
        "beta": float(beta),
        "ansatz": str(ansatz),
        "energy_per_site": float(energy_per_site),
        "spinon_gap": float(spinon_gap),
        "condensate_density": float(condensate_density),
        "n_spin": int(len(lam_arr)),
        "n_bond": int(len(A_arr)),
    }
    if metadata:
        for k, v in metadata.items():
            if k not in save_dict:
                save_dict[k] = v
    np.savez(npz_path, **save_dict)

    # 同时写出人类可读摘要
    b_types = np.array([BOND_TYPE_MAP[b[0]] for b in RAW_3J_KAGOME_BONDS], dtype=int)
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write("# 27-site 3J Kagome SWB Saddle Point Results (DM = 0)\n")
        f.write(f"J1 = {J1:.12g}\n")
        f.write(f"J2 = {J2:.12g}\n")
        f.write(f"Jh = {Jh:.12g}\n")
        f.write(f"S = {S:.12g}\n")
        f.write(f"L1 = {L1}\n")
        f.write(f"mode = {mode}\n")
        f.write(f"beta = {beta:.12g}\n")
        f.write(f"ansatz = {ansatz}\n")
        f.write(f"energy_per_site = {energy_per_site:.15e}\n")
        f.write(f"spinon_gap = {spinon_gap:.15e}\n")
        f.write(f"condensate_density = {condensate_density:.15e}\n")
        f.write(f"lam_H_mean = {float(np.mean(lam_arr[:18])):.15e}\n")
        f.write(f"lam_B_mean = {float(np.mean(lam_arr[18:])):.15e}\n")
        for t_id, t_name in BOND_TYPE_NAMES.items():
            mask = (b_types == t_id)
            f.write(f"abs_A_{t_name}_mean = {float(np.mean(np.abs(A_arr[mask]))):.15e}\n")
            f.write(f"abs_B_{t_name}_mean = {float(np.mean(np.abs(B_arr[mask]))):.15e}\n")
        if metadata:
            for extra_key in ("eps1_216_raw", "eps1_216_reg", "energy_total_1overN"):
                if extra_key in metadata and np.isfinite(float(metadata[extra_key])):
                    f.write(f"{extra_key} = {float(metadata[extra_key]):.15e}\n")
        f.write(f"npz_file = {npz_path}\n")

    if verbose:
        print(f"鞍点结果已保存到: {npz_path} (摘要: {dat_path})")
    return npz_path


def read_results_from_file(filename: str) -> Dict[str, Any]:
    """从 .npz 或配套 .dat 文件读取 27-site 3J kagome 鞍点优化结果。"""
    npz_path = filename if filename.endswith(".npz") else filename + ".npz"
    if not os.path.exists(npz_path):
        if os.path.exists(filename) and filename.endswith(".dat"):
            # 尝试从 .dat 中解析 npz_file
            with open(filename, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip().startswith("npz_file"):
                        candidate = line.split("=", 1)[1].strip()
                        if os.path.exists(candidate):
                            npz_path = candidate
                            break
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"找不到鞍点数据文件: {npz_path} (原始输入: {filename})")

    data = np.load(npz_path, allow_pickle=True)
    result: Dict[str, Any] = {}
    for key in data.files:
        val = data[key]
        if val.ndim == 0:
            result[key] = val.item()
        else:
            result[key] = val
    return result


def load_spectral_data(filepath: str) -> Dict[str, Any]:
    """加载保存的光谱 .npz 数据文件。"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    data = np.load(filepath, allow_pickle=True)
    return {k: (data[k].item() if data[k].ndim == 0 else data[k]) for k in data.files}


def plot_point_bond_check(
    filepath_unit_vector: str = "unit_vector.in",
    filepath_bond: str = "bond.log",
    filepath_spin: str = "cellspin.in",
    save_path: Optional[str] = None,
):
    """绘制 27-site 3J kagome 原胞格点、J1/J2/Jh 三类键型及 bond.log 参考方向箭头核验图。"""
    from matplotlib.lines import Line2D

    dim, unit_vectors = read_unit_vectors(filepath=filepath_unit_vector)
    if dim != 2:
        raise ValueError(f"仅支持 2D 可视化，当前 dim={dim}")
    _, n_spin, spin_positions = read_spin_in_cell(dim=dim, filepath=filepath_spin)
    bond_table, _, _ = read_bond_table(filepath=filepath_bond)

    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    type_colors = {0: "#1f77b4", 1: "#d62728", 2: "#2ca02c"}  # J1=blue, J2=red, Jh=green
    type_labels = {0: r"$J_1$ (18)", 1: r"$J_2$ (18)", 2: r"$J_{\bigcirc}$ (18)"}

    for row in bond_table:
        i, j = int(row[0]), int(row[1])
        sx, sy = row[2], row[3]
        btype = int(row[6])
        col = type_colors[btype]
        pos_i = spin_positions[i]
        pos_j = spin_positions[j] + sx * unit_vectors[0] + sy * unit_vectors[1]
        ax.plot(
            [pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]],
            color=col, linewidth=2.3, alpha=0.9, zorder=2,
        )
        # 在每条键中点沿 bond.log 固定参考方向 i -> j 绘制箭头
        vec = pos_j - pos_i
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            d = vec / norm
            mid = 0.5 * (pos_i + pos_j)
            ax.annotate(
                "",
                xy=(mid[0] + 0.14 * d[0], mid[1] + 0.14 * d[1]),
                xytext=(mid[0] - 0.14 * d[0], mid[1] - 0.14 * d[1]),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.45,head_width=0.24",
                    color=col, lw=1.4, shrinkA=0, shrinkB=0,
                ),
                zorder=4,
            )

    # 区分六角环格点 (1..18) 与桥接格点 (19..27)
    ax.scatter(
        spin_positions[:18, 0], spin_positions[:18, 1],
        c="#111111", edgecolors="black", s=105, zorder=5,
    )
    ax.scatter(
        spin_positions[18:, 0], spin_positions[18:, 1],
        c="#ff9800", edgecolors="black", marker="s", s=105, linewidth=1.0, zorder=5,
    )

    for idx in range(n_spin):
        ax.text(
            spin_positions[idx, 0] + 0.10, spin_positions[idx, 1] + 0.08,
            str(idx + 1), fontsize=8.5, fontweight="bold", zorder=6,
        )

    # 绘制 27-site 磁原胞平行四边形边界
    origin = np.array([0.0, 0.0])
    A1, A2 = unit_vectors[0], unit_vectors[1]
    cell_poly = np.array([origin, A1, A1 + A2, A2, origin])
    ax.plot(cell_poly[:, 0], cell_poly[:, 1], "k:", linewidth=1.4, alpha=0.75, zorder=3)

    handles = [
        Line2D([0], [0], color=type_colors[1], lw=2.4, label=type_labels[1]),
        Line2D([0], [0], color=type_colors[2], lw=2.4, label=type_labels[2]),
        Line2D([0], [0], color=type_colors[0], lw=2.4, label=type_labels[0]),
        Line2D([0], [0], color="k", ls=":", lw=1.4, label="27-site cell"),
        Line2D([0], [0], color="#444444", lw=1.4, marker=">", markersize=6, label=r"bond.log ref. ($i\to j$)"),
        Line2D([0], [0], color="none", marker="o", markerfacecolor="#111111",
               markeredgecolor="black", markersize=8.5, label="Hexagon (1–18)"),
        Line2D([0], [0], color="none", marker="s", markerfacecolor="#ff9800",
               markeredgecolor="black", markersize=8.5, label="Bridge (19–27)"),
    ]

    ax.set_xlabel(r"$x / a_{\mathrm{nn}}$", fontsize=12)
    ax.set_ylabel(r"$y / a_{\mathrm{nn}}$", fontsize=12)
    ax.set_xlim(-3.45, 6.45)
    ax.set_ylim(-0.28, 5.45)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=handles, loc="upper right", fontsize=9.5, framealpha=0.92)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        plt.close(fig)
    else:
        plt.show()
    return fig
