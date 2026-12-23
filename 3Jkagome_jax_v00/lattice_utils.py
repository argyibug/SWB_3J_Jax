"""
27-site 3J Kagome 晶格倒空间与高对称路径工具

依据:
- kagome_test_DM_06.jl: 27-site 磁原胞基矢 A1=(6,0), A2=(-3, 3*sqrt(3)) 及 [H,0] / [1-(1/2)K, K] 扫描路径
- 2609.11745v1.pdf (Fig. 2 & Fig. 3): 1-site / 3-site kagome / 9-site 3J 布里渊区以及 K1, K2, M1, M2 特征动量点
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


# 27-site 超胞正格矢 (行向量: A1, A2; 最近邻键长 a_nn = 1)
KAGOME27_LATTICE_BASIS = np.array(
    [
        [6.0, 0.0],
        [-3.0, 3.0 * np.sqrt(3.0)],
    ],
    dtype=np.float64,
)

# 27-site 超胞倒格矢 (行向量: B1, B2; 满足 A_i · B_j = 2π δ_ij)
KAGOME27_RECIPROCAL_BASIS = 2.0 * np.pi * np.linalg.inv(KAGOME27_LATTICE_BASIS).T

# 1-site 底层三角网格、3-site kagome 原胞、9-site 3J 结构原胞的倒格矢
TRIANGULAR_1SITE_RECIP_BASIS = 6.0 * KAGOME27_RECIPROCAL_BASIS
KAGOME_3SITE_RECIP_BASIS = 3.0 * KAGOME27_RECIPROCAL_BASIS

# 特征动量点 (27-site 超胞 RLU (H, K), 即 q = H * B1 + K * B2)
# - K1: J1 > J2 的 (1/3, 1/3) 有序相主布拉格峰 (对应论文 Fig. 2(a))
# - K2: J2 > J1 的 (1/3, 1/3) 有序相主布拉格峰 (对应论文 Fig. 2(b))
# - M1, M2: QSL 与 KSL 相判据动量点 (对应论文 Fig. 2(c, d) 与 Fig. 3(d, e))
CHARACTERISTIC_Q_RLU: Dict[str, np.ndarray] = {
    "K1": np.array([3.0, 1.0], dtype=np.float64),     # (kx/pi, ky/pi) = (1, 5/(3*sqrt(3))) ≈ (1.0, 0.9623)
    "K1_alt": np.array([3.0, -1.0], dtype=np.float64), # (kx/pi, ky/pi) = (1, 1/(3*sqrt(3))) ≈ (1.0, 0.1925)
    "K2": np.array([3.0, 2.0], dtype=np.float64),     # (kx/pi, ky/pi) = (1, 7/(3*sqrt(3))) ≈ (1.0, 1.3472)
    "K2_alt": np.array([3.0, -2.0], dtype=np.float64), # (kx/pi, ky/pi) = (1, -1/(3*sqrt(3))) ≈ (1.0, -0.1925)
    "M1": np.array([0.0, 3.0], dtype=np.float64),     # (kx/pi, ky/pi) = (0, 2/sqrt(3)) ≈ (0.0, 1.1547)
    "M2": np.array([3.0, -3.0], dtype=np.float64),    # (kx/pi, ky/pi) = (1, -1/sqrt(3)) ≈ (1.0, -0.5774)
    "Q13": np.array([2.0, 0.0], dtype=np.float64),    # kagome_test_DM_06.jl 中 [2, 0] 狄拉克锥/有序波矢
}


def rlu_to_cartesian(q_rlu: np.ndarray) -> np.ndarray:
    """将 27-site 倒空间分数坐标 (H, K) 转换为笛卡尔动量 (qx, qy) = H*B1 + K*B2。"""
    return np.asarray(q_rlu, dtype=np.float64) @ KAGOME27_RECIPROCAL_BASIS


def cartesian_to_rlu(q_cart: np.ndarray) -> np.ndarray:
    """将笛卡尔动量 (qx, qy) 转换为 27-site 倒空间分数坐标 (H, K)。"""
    return np.asarray(q_cart, dtype=np.float64) @ (KAGOME27_LATTICE_BASIS.T / (2.0 * np.pi))


def rlu_to_cell_momentum(q_rlu: np.ndarray) -> np.ndarray:
    """
    将 27-site RLU (H, K) 转换为超胞投影动量 (q1, q2) = (q·A1, q·A2) = 2π (H, K)，
    与 Hamiltonian_jax 中 kr = k1 * shift_x + k2 * shift_y 严格一致。
    """
    return 2.0 * np.pi * np.asarray(q_rlu, dtype=np.float64)


def convert_to_cartesian_coordinates(k_path: np.ndarray) -> np.ndarray:
    """兼容旧接口：将 27-site RLU 路径 (H, K) 转换为超胞投影动量 (q1, q2) = 2π (H, K)。"""
    return rlu_to_cell_momentum(k_path)


def build_supercell_k_mesh(L1: int, L2: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建 27-site 超胞布里渊区均匀 L1 × L2 动量网格，返回 (k1, k2) = (k·A1, k·A2)。
    总原胞数 N_c = L1 * L2，总自旋格点数 N_s = 27 * L1 * L2。
    """
    if L2 is None:
        L2 = L1
    k1_1d = (2.0 * np.pi / L1) * np.arange(L1, dtype=np.float64)
    k2_1d = (2.0 * np.pi / L2) * np.arange(L2, dtype=np.float64)
    k1_2d, k2_2d = np.meshgrid(k1_1d, k2_1d, indexing="ij")
    return k1_2d.flatten(), k2_2d.flatten()


def build_k_path(
    high_symmetry_points: list,
    labels: list,
    n_points_per_segment: int,
    reciprocal_basis: Optional[np.ndarray] = KAGOME27_RECIPROCAL_BASIS,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[str]]:
    """
    构建沿高对称点连线的动量路径 (返回 RLU 坐标、笛卡尔路径累计距离、刻度位置与标签)。
    """
    n_segments = len(high_symmetry_points) - 1
    k_path = []
    k_distances = []
    k_tick_positions: List[float] = []
    distance = 0.0

    def _metric(pt: np.ndarray) -> np.ndarray:
        return pt if reciprocal_basis is None else pt @ reciprocal_basis

    for i in range(n_segments):
        start_pt = np.asarray(high_symmetry_points[i], dtype=np.float64)
        end_pt = np.asarray(high_symmetry_points[i + 1], dtype=np.float64)
        if i == 0:
            k_tick_positions.append(distance)

        for j in range(n_points_per_segment):
            if i == n_segments - 1 and j == n_points_per_segment - 1:
                pt = end_pt
            else:
                t = j / n_points_per_segment
                pt = (1.0 - t) * start_pt + t * end_pt

            k_path.append(pt)
            k_distances.append(distance)

            if j < n_points_per_segment - 1:
                next_t = (j + 1) / n_points_per_segment
                next_pt = (1.0 - next_t) * start_pt + next_t * end_pt
                distance += float(np.linalg.norm(_metric(next_pt) - _metric(pt)))
            elif i < n_segments - 1:
                distance += float(np.linalg.norm(_metric(end_pt) - _metric(pt)))

        k_tick_positions.append(distance)

    return np.asarray(k_path, dtype=np.float64), np.asarray(k_distances, dtype=np.float64), k_tick_positions, list(labels)


def get_kagome3j_path(
    path_name: str = "H0",
    n_points_per_segment: int = 24,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[str]]:
    """
    获取 27-site 3J kagome 标准高对称点路径 (坐标均为 27-site RLU):

    可选 path_name:
    - "H0" (默认, 对应 kagome_test_DM_06.jl lines 253 & 1019):
        [0,0] -> [1,0] -> [2,0] -> [3,0] -> [4,0] -> [5,0] -> [6,0]
        标签: ["Γ'", "1/3", "2/3", "Γ", "4/3", "5/3", "Γ'"]
    - "MK" (对应 kagome_test_DM_06.jl line 1001, [1-(1/2)K, K] 切线):
        [5,-4] -> [4.5,-3] -> [4,-2] -> [3,0] -> [2,2] -> [1.5,3] -> [1,4]
        标签: ["", "M", "K", "Γ", "K", "M", ""]
    - "extended" (覆盖 Γ -> M1 -> K1 -> Γ' -> K2 -> M2 -> Γ 完整特征点):
        [0,0] -> [0,3] -> [3,1] -> [3,0] -> [3,2] -> [3,-3] -> [0,0]
        标签: ["Γ", "M1", "K1", "Γ_kag", "K2", "M2", "Γ"]
    """
    if path_name == "H0":
        pts = [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]]
        labels = ["Γ'", "1/3", "2/3", "Γ", "4/3", "5/3", "Γ'"]
    elif path_name == "MK":
        pts = [[5, -4], [4.5, -3], [4, -2], [3, 0], [2, 2], [1.5, 3], [1, 4]]
        labels = ["", "M", "K", "Γ", "K", "M", ""]
    elif path_name == "extended":
        pts = [[0, 0], [0, 3], [3, 1], [3, 0], [3, 2], [3, -3], [0, 0]]
        labels = ["Γ", "M1", "K1", "Γ_k", "K2", "M2", "Γ"]
    else:
        raise ValueError(f"未知路径名 '{path_name}'，可选: 'H0', 'MK', 'extended'")

    return build_k_path(pts, labels, n_points_per_segment, reciprocal_basis=KAGOME27_RECIPROCAL_BASIS)


def get_bz_hexagons_cart() -> Dict[str, np.ndarray]:
    """
    返回论文 Fig. 2 中的三个六边形布里渊区顶点坐标 (单位: 笛卡尔动量 / π):
    - "triangular_1site": 1-site 三角网格扩展 BZ (外切半径 4/3, 边到原点距离 2/sqrt(3))
    - "kagome_3site":     3-site kagome BZ (外切半径 2/3, 边到原点距离 1/sqrt(3))
    - "kagome_9site":     9-site 3J 模型 BZ (旋转 30°, 外切半径 2/(3*sqrt(3)))
    """
    angles_flat_top = np.deg2rad([0, 60, 120, 180, 240, 300, 0])
    angles_pointy_top = np.deg2rad([30, 90, 150, 210, 270, 330, 30])

    r_tri = 4.0 / 3.0
    r_kag = 2.0 / 3.0
    r_9site = 2.0 / (3.0 * np.sqrt(3.0))

    return {
        "triangular_1site": np.column_stack([r_tri * np.cos(angles_flat_top), r_tri * np.sin(angles_flat_top)]),
        "kagome_3site": np.column_stack([r_kag * np.cos(angles_flat_top), r_kag * np.sin(angles_flat_top)]),
        "kagome_9site": np.column_stack([r_9site * np.cos(angles_pointy_top), r_9site * np.sin(angles_pointy_top)]),
    }


def get_kagome9_tiled_hexagons() -> List[np.ndarray]:
    """
    返回论文 Fig. 2 中的 7 个平铺 9-site 3J 布里渊区绿色六边形 (单位: 笛卡尔动量 / π):
    1 个中心六边形 + 6 个以 3-site kagome BZ 顶点为中心的环绕六边形。
    """
    hexes = get_bz_hexagons_cart()
    base = hexes["kagome_9site"]
    centers = [np.array([0.0, 0.0])] + [hexes["kagome_3site"][i] for i in range(6)]
    return [base + c[None, :] for c in centers]
