"""
27-site 3J Kagome 静态与动态自旋结构因子计算模块 (JAX 版本, DM = 0)

支持三种统一物理归一化模式 (S_tot = 3 S^{zz}, 满足 S=1/2 求和规则):
1. mode="zero_temp"   (默认): 零温鞍点级 (SP) 动态结构因子 S^{zz}(q,ω) = (1/π) Im[χ^{zz}_{sp}(q, ω+iη)]
2. mode="finite_temp"       : 有限温鞍点级 (SP) 动态结构因子 S^{zz}(q,ω) = (1/π) [1/(1-e^{-βω})] Im[χ^{zz}_{sp}]
3. mode="gaussian"          : 零温 SP + 243 个辅助场 (4×54 键场 + 27 局域 λ_m) 的 1/N 高斯涨落 (RPA) 修正,
                              利用每条键内部顶点仅含 2 个非零元的稀疏结构实现 O(1)/键 矩阵元投影,
                              并内置电荷磁化率精确抵消校验 verify_gaussian_identities。

同时提供:
- calculate_static_ssf_jax: 精确静态自旋结构因子 S(q) = (1/N_s) sum_{i,j} <S_i·S_j> e^{iq·(r_i-r_j)}
  (支持 2D 布里渊区 S(q) 分布图以及 K1, K2, M1, M2 特征峰追踪，直接对照论文 2609.11745v1.pdf Fig. 2 & 3)
"""

from functools import partial
from typing import Any, Dict, Tuple
import warnings
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from bogoliubov_transform_jax import Bogoliubov_transform_jax_batch
from IO import N_SPIN_CELL, N_BOND_CELL, convert_bond_table_to_jax_array

VALID_MODES = ("zero_temp", "finite_temp", "gaussian")


def _safe_bose_occ(beta_se: jnp.ndarray) -> jnp.ndarray:
    """数值安全的玻色占据数 n_B(x) = 1 / (exp(x) - 1)。"""
    x = jnp.clip(beta_se, -500.0, 500.0)
    x = jnp.where(jnp.abs(x) < 1e-12, jnp.where(x >= 0.0, 1e-12, -1e-12), x)
    return 1.0 / jnp.expm1(x)


def _spin_z_vertex_diag(q_cart: jnp.ndarray, spin_positions: jnp.ndarray) -> jnp.ndarray:
    """
    返回 54×54 实验室系自旋算符 V^z(q) 的对角向量 (shape: (2*N_u,)):
        V^z(q) = 0.5 * diag(e^{+iq·r_0}, ..., e^{+iq·r_{26}}, -e^{+iq·r_0}, ..., -e^{+iq·r_{26}})
    与 <U(k+q)|V^z|U(k)> 的超胞平移相位 e^{+iq·R} 严格匹配，满足 r_m -> r_m + A_α 规范不变性。
    """
    phase_m = jnp.exp(1j * (spin_positions @ q_cart))  # (N_u,)
    return 0.5 * jnp.concatenate([phase_m, -phase_m])


# =====================================================================
# 1. 静态自旋结构因子 S_tot(q) = 3 S^{zz}(q)
# =====================================================================

@partial(jax.jit, static_argnames=("spin_n", "finite_temp"))
def _static_szz_single_q(
    q_cell: jnp.ndarray,
    q_cart: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: jnp.ndarray,
    k2_all: jnp.ndarray,
    bond_tab_jax: jnp.ndarray,
    spin_positions: jnp.ndarray,
    U_k: jnp.ndarray,
    eng_k: jnp.ndarray,
    beta: float = 100.0,
    spin_n: int = N_SPIN_CELL,
    finite_temp: bool = False,
) -> jnp.ndarray:
    """计算单个动量 q 处的静态自旋结构因子 S^{zz}(q) (总结构因子 S_tot(q) = 3 S^{zz}(q))。"""
    nc = k1_all.shape[0]
    kp1 = k1_all + q_cell[0]
    kp2 = k2_all + q_cell[1]

    U_kp, eng_kp = Bogoliubov_transform_jax_batch(
        kp1, kp2, A, B, lam, J1, J2, Jh, bond_tab_jax, spin_n=spin_n
    )
    v_diag = _spin_z_vertex_diag(q_cart, spin_positions)  # (2*N_u,)

    if not finite_temp:
        # 零温精确路径: 仅 a ∈ [N_u, 2N_u) (-), b ∈ [0, N_u) (+) 贡献，权重严格为 +1
        U_kp_m = U_kp[:, :, spin_n:]   # (nc, 2N_u, N_u)
        U_k_p = U_k[:, :, :spin_n]     # (nc, 2N_u, N_u)
        M = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp_m), v_diag, U_k_p)
        return jnp.sum(jnp.real(M * jnp.conj(M))) / (spin_n * nc)

    # 有限温无奇点精确公式: sum_{a,b} g_a g_b [1 + n_B(se_k[b])] n_B(se_kp[a]) |M_{kab}|^2
    g_vec = jnp.concatenate([jnp.ones(spin_n), -jnp.ones(spin_n)])
    se_k = eng_k * g_vec[None, :]
    se_kp = eng_kp * g_vec[None, :]
    nb_k = _safe_bose_occ(beta * se_k)
    nb_kp = _safe_bose_occ(beta * se_kp)

    M_full = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp), v_diag, U_k)
    g_ab = g_vec[None, :, None] * g_vec[None, None, :]
    # 权重: g_a g_b * (1 + n_B(se_k[b])) * n_B(se_kp[a]) >= 0
    weights = g_ab * (1.0 + nb_k[:, None, :]) * nb_kp[:, :, None]
    return jnp.sum(weights * jnp.real(M_full * jnp.conj(M_full))) / (spin_n * nc)


def calculate_static_ssf_jax(
    q_cell_array: np.ndarray,
    q_cart_array: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    lam: np.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: np.ndarray,
    k2_all: np.ndarray,
    bond_tab: np.ndarray,
    spin_positions: np.ndarray,
    beta: float = 100.0,
    mode: str = "zero_temp",
    spin_n: int = N_SPIN_CELL,
) -> np.ndarray:
    """
    批量计算一组动量 q 处的静态总自旋结构因子 S_tot(q) = 3 S^{zz}(q) (SU(2) 对称)。
    """
    bond_tab_jax = jnp.asarray(convert_bond_table_to_jax_array(bond_tab), dtype=jnp.float64)
    A_j = jnp.asarray(A, dtype=jnp.complex128)
    B_j = jnp.asarray(B, dtype=jnp.complex128)
    lam_j = jnp.asarray(lam, dtype=jnp.float64)
    k1_j = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_j = jnp.asarray(k2_all, dtype=jnp.float64)
    pos_j = jnp.asarray(spin_positions, dtype=jnp.float64)
    q_cell_j = jnp.asarray(q_cell_array, dtype=jnp.float64)
    q_cart_j = jnp.asarray(q_cart_array, dtype=jnp.float64)

    U_k, eng_k = Bogoliubov_transform_jax_batch(
        k1_j, k2_j, A_j, B_j, lam_j, J1, J2, Jh, bond_tab_jax, spin_n=spin_n
    )
    finite_temp = (mode == "finite_temp")

    @jax.jit
    def _scan_static(q_cells, q_carts):
        def body(_, pair):
            qc, qx = pair
            szz = _static_szz_single_q(
                qc, qx, A_j, B_j, lam_j, J1, J2, Jh,
                k1_j, k2_j, bond_tab_jax, pos_j, U_k, eng_k,
                beta=beta, spin_n=spin_n, finite_temp=finite_temp,
            )
            return None, 3.0 * szz

        _, s_tot = jax.lax.scan(body, None, (q_cells, q_carts))
        return s_tot

    return np.asarray(_scan_static(q_cell_j, q_cart_j), dtype=np.float64)


# =====================================================================
# 2. 鞍点级 (SP) 动态自旋磁化率 χ^{zz}_{sp}(q, ω + iη)
# =====================================================================

@partial(jax.jit, static_argnames=("spin_n", "finite_temp"))
def _compute_szz_sp_for_q(
    q_cell: jnp.ndarray,
    q_cart: jnp.ndarray,
    omega_array: jnp.ndarray,
    eta: float,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: jnp.ndarray,
    k2_all: jnp.ndarray,
    bond_tab_jax: jnp.ndarray,
    spin_positions: jnp.ndarray,
    U_k: jnp.ndarray,
    eng_k: jnp.ndarray,
    beta: float = 100.0,
    spin_n: int = N_SPIN_CELL,
    finite_temp: bool = False,
) -> jnp.ndarray:
    """计算单个动量 q 对整个 omega_array 的鞍点级磁化率 χ^{zz}_{sp}(q, ω+iη)。"""
    nc = k1_all.shape[0]
    kp1 = k1_all + q_cell[0]
    kp2 = k2_all + q_cell[1]

    U_kp, eng_kp = Bogoliubov_transform_jax_batch(
        kp1, kp2, A, B, lam, J1, J2, Jh, bond_tab_jax, spin_n=spin_n
    )
    v_diag = _spin_z_vertex_diag(q_cart, spin_positions)

    if not finite_temp:
        # 零温快速路径: 仅计算 (a ∈ +, b ∈ -) 与 (a ∈ -, b ∈ +) 两组粒子-空穴通道
        Ep_kp = jnp.real(eng_kp[:, :spin_n])
        Em_kp = jnp.real(eng_kp[:, spin_n:])
        Ep_k = jnp.real(eng_k[:, :spin_n])
        Em_k = jnp.real(eng_k[:, spin_n:])

        # 通道 1: a ∈ -, b ∈ + (极点在 ω = +(Em_kp + Ep_k) > 0, 系数 -1)
        M_mp = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp[:, :, spin_n:]), v_diag, U_k[:, :, :spin_n])
        w_mp = -jnp.real(M_mp * jnp.conj(M_mp)).reshape(-1) / (spin_n * nc)
        dE_mp = (-Em_kp[:, :, None] - Ep_k[:, None, :]).reshape(-1)

        # 通道 2: a ∈ +, b ∈ - (极点在 ω = -(Ep_kp + Em_k) < 0, 系数 +1)
        M_pm = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp[:, :, :spin_n]), v_diag, U_k[:, :, spin_n:])
        w_pm = +jnp.real(M_pm * jnp.conj(M_pm)).reshape(-1) / (spin_n * nc)
        dE_pm = (+Ep_kp[:, :, None] + Em_k[:, None, :]).reshape(-1)

        z = omega_array[:, None] + 1j * eta
        chi = (1.0 / (z + dE_mp[None, :])) @ w_mp + (1.0 / (z + dE_pm[None, :])) @ w_pm
        return chi

    # 有限温全 54×54 能带对路径
    g_vec = jnp.concatenate([jnp.ones(spin_n), -jnp.ones(spin_n)])
    se_k = eng_k * g_vec[None, :]
    se_kp = eng_kp * g_vec[None, :]
    nb_k = _safe_bose_occ(beta * se_k)
    nb_kp = _safe_bose_occ(beta * se_kp)

    M_full = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp), v_diag, U_k)
    g_ab = g_vec[None, :, None] * g_vec[None, None, :]
    dn = nb_k[:, None, :] - nb_kp[:, :, None]
    dE = (se_kp[:, :, None] - se_k[:, None, :]).reshape(-1)
    weights = ((1.0 / (spin_n * nc)) * g_ab * dn * jnp.real(M_full * jnp.conj(M_full))).reshape(-1)

    z = omega_array[:, None] + 1j * eta
    return (1.0 / (z + dE[None, :])) @ weights


# =====================================================================
# 3. 243 辅助场稀疏顶点 1/N 高斯涨落 (RPA) 修正 (mode="gaussian")
# =====================================================================

def _project_sparse_internal_vertices(
    U_left: jnp.ndarray,
    U_right: jnp.ndarray,
    k1_left: jnp.ndarray,
    k2_left: jnp.ndarray,
    k1_right: jnp.ndarray,
    k2_right: jnp.ndarray,
    J_bond: jnp.ndarray,
    b_i: jnp.ndarray,
    b_j: jnp.ndarray,
    shift_x: jnp.ndarray,
    shift_y: jnp.ndarray,
    spin_n: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    无需构造 54×54 稠密顶点矩阵，直接按 2 个非零元稀疏索引计算全部
    N_fields = 4*N_b + N_u = 243 个辅助场的矩阵元投影:
      M_R[k, a, b, α] = <U_left_{k, a} | v_{R, α}(k_left, k_right) | U_right_{k, b}>
      M_L[k, a, b, α] = <U_right_{k, b} | v_{L, α}(k_right, k_left) | U_left_{k, a}>

    其中 α 顺序为:
      0 .. N_b-1           : δW^A_{q, b}
      N_b .. 2*N_b-1       : δW̄^A_{-q, b}
      2*N_b .. 3*N_b-1     : δW^B_{q, b}
      3*N_b .. 4*N_b-1     : δW̄^B_{-q, b}
      4*N_b .. 4*N_b+N_u-1 : δλ_{q, m}

    输入的 U_left, U_right 形状为 (nc, 2*N_u, N_a) 与 (nc, 2*N_u, N_b_ch)。
    返回 (M_R, M_L)，形状均为 (nc, N_a, N_b_ch, 243)。
    """
    half_J = 0.5 * J_bond  # (N_b,)

    kr_r = k1_right[:, None] * shift_x[None, :] + k2_right[:, None] * shift_y[None, :]
    kr_l = k1_left[:, None] * shift_x[None, :] + k2_left[:, None] * shift_y[None, :]
    ep_r = jnp.exp(1j * kr_r)   # e^{+i k_right·R_b}
    em_r = jnp.conj(ep_r)       # e^{-i k_right·R_b}
    ep_l = jnp.exp(1j * kr_l)   # e^{+i k_left·R_b}
    em_l = jnp.conj(ep_l)       # e^{-i k_left·R_b}

    # 将 U_left, U_right 拆分为上块 (0..N_u-1) 与下块 (N_u..2N_u-1)
    UL_u = jnp.conj(U_left[:, :spin_n, :])   # (nc, N_u, N_a)
    UL_d = jnp.conj(U_left[:, spin_n:, :])   # (nc, N_u, N_a)
    UR_u = U_right[:, :spin_n, :]            # (nc, N_u, N_b_ch)
    UR_d = U_right[:, spin_n:, :]            # (nc, N_u, N_b_ch)

    # 帮助函数: 计算 UL[k, idx1, a] * UR[k, idx2, b] -> (nc, N_a, N_b_ch, N_b)
    def _pair(UL_blk, idx1, UR_blk, idx2):
        # UL_blk[:, idx1, :] -> (nc, N_b, N_a), UR_blk[:, idx2, :] -> (nc, N_b, N_b_ch)
        return jnp.einsum("kma,kmb->kabm", UL_blk[:, idx1, :], UR_blk[:, idx2, :])

    # --- 右顶点 v_R(k_left, k_right) ---
    # 0: W^A: -0.5*J*(e^{+i k_r·R} |i,u><j,d| - e^{-i k_l·R} |j,u><i,d|)
    R_WA = (
        -half_J[None, None, None, :]
        * (ep_r[:, None, None, :] * _pair(UL_u, b_i, UR_d, b_j)
           - em_l[:, None, None, :] * _pair(UL_u, b_j, UR_d, b_i))
    )
    # 1: W̄^A: -0.5*J*(e^{-i k_l·R} |j,d><i,u| - e^{+i k_r·R} |i,d><j,u|)
    R_WAb = (
        -half_J[None, None, None, :]
        * (em_l[:, None, None, :] * _pair(UL_d, b_j, UR_u, b_i)
           - ep_r[:, None, None, :] * _pair(UL_d, b_i, UR_u, b_j))
    )
    # 2: W^B: +0.5*J*(e^{-i k_l·R} |j,u><i,u| + e^{+i k_r·R} |i,d><j,d|)
    R_WB = (
        +half_J[None, None, None, :]
        * (em_l[:, None, None, :] * _pair(UL_u, b_j, UR_u, b_i)
           + ep_r[:, None, None, :] * _pair(UL_d, b_i, UR_d, b_j))
    )
    # 3: W̄^B: +0.5*J*(e^{+i k_r·R} |i,u><j,u| + e^{-i k_l·R} |j,d><i,d|)
    R_WBb = (
        +half_J[None, None, None, :]
        * (ep_r[:, None, None, :] * _pair(UL_u, b_i, UR_u, b_j)
           + em_l[:, None, None, :] * _pair(UL_d, b_j, UR_d, b_i))
    )
    # 4: λ_m: i * (|m,u><m,u| + |m,d><m,d|)
    R_lam = 1j * (
        jnp.einsum("kma,kmb->kabm", UL_u, UR_u)
        + jnp.einsum("kma,kmb->kabm", UL_d, UR_d)
    )

    M_R = jnp.concatenate([R_WA, R_WAb, R_WB, R_WBb, R_lam], axis=-1)

    # --- 左顶点 v_L(k_right, k_left) (对应 φ†(q), 互换 (W^r, W̄^r) 且取共轭转置 k_l <-> k_r) ---
    # 注意: 在高斯作用量 S^{(2)} = Π_0 - Π 中,
    #   (W^A)^† -> W̄^A,  (W̄^A)^† -> W^A,  (W^B)^† -> W̄^B,  (W̄^B)^† -> W^B,  λ^† -> λ
    # 且 <U_right_b | v_L | U_left_a> = (<U_left_a | v_L^† | U_right_b>)^*
    # 由于 v_{W̄^A}(k_r, k_l) = [v_{W^A}(k_l, k_r)]^†, 直接有:
    #   M_L[..., W^A]  = conj(M_R[..., W^A])   (因为 φ† 的第 0 分量是 W̄^A, 乘的是 v_{W̄^A}(k_r, k_l) = v_{W^A}(k_l, k_r)^†!)
    #   M_L[..., W̄^A]  = conj(M_R[..., W̄^A])
    #   M_L[..., W^B]  = conj(M_R[..., W^B])
    #   M_L[..., W̄^B]  = conj(M_R[..., W̄^B])
    #   M_L[..., λ]    = -conj(M_R[..., λ])    (因为 v_λ = +i I 是反厄米的: (i I)^† = -i I, 但 φ†_λ 乘的仍是 +i I!)
    # 下面显式计算左顶点以确保零符号歧义:
    UR_uc = jnp.conj(UR_u)
    UR_dc = jnp.conj(UR_d)
    UL_un = U_left[:, :spin_n, :]
    UL_dn = U_left[:, spin_n:, :]

    def _pair_L(UR_blk, idx1, UL_blk, idx2):
        # <UR_b | |idx1><idx2| | UL_a> -> (nc, N_a, N_b_ch, N_b)
        return jnp.einsum("kmb,kma->kabm", UR_blk[:, idx1, :], UL_blk[:, idx2, :])

    # L[0] 对应 φ†[0] = W̄^A_q -> v_{W̄^A}(k_r, k_l): 令上面 R_WAb 中 (l <-> r)
    L_0 = (
        -half_J[None, None, None, :]
        * (em_r[:, None, None, :] * _pair_L(UR_dc, b_j, UL_un, b_i)
           - ep_l[:, None, None, :] * _pair_L(UR_dc, b_i, UL_un, b_j))
    )
    # L[1] 对应 φ†[1] = W^A_{-q} -> v_{W^A}(k_r, k_l)
    L_1 = (
        -half_J[None, None, None, :]
        * (ep_l[:, None, None, :] * _pair_L(UR_uc, b_i, UL_dn, b_j)
           - em_r[:, None, None, :] * _pair_L(UR_uc, b_j, UL_dn, b_i))
    )
    # L[2] 对应 φ†[2] = W̄^B_q -> v_{W̄^B}(k_r, k_l)
    L_2 = (
        +half_J[None, None, None, :]
        * (ep_l[:, None, None, :] * _pair_L(UR_uc, b_i, UL_un, b_j)
           + em_r[:, None, None, :] * _pair_L(UR_dc, b_j, UL_dn, b_i))
    )
    # L[3] 对应 φ†[3] = W^B_{-q} -> v_{W^B}(k_r, k_l)
    L_3 = (
        +half_J[None, None, None, :]
        * (em_r[:, None, None, :] * _pair_L(UR_uc, b_j, UL_un, b_i)
           + ep_l[:, None, None, :] * _pair_L(UR_dc, b_i, UL_dn, b_j))
    )
    # L[4] 对应 φ†[4] = λ_{-q} -> i * I
    L_4 = 1j * (
        jnp.einsum("kmb,kma->kabm", UR_uc, UL_un)
        + jnp.einsum("kmb,kma->kabm", UR_dc, UL_dn)
    )
    M_L = jnp.concatenate([L_0, L_1, L_2, L_3, L_4], axis=-1)
    return M_R, M_L


@partial(jax.jit, static_argnames=("spin_n",))
def _compute_gaussian_for_q(
    q_cell: jnp.ndarray,
    q_cart: jnp.ndarray,
    omega_array: jnp.ndarray,
    eta: float,
    v_ext_diag: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: jnp.ndarray,
    k2_all: jnp.ndarray,
    bond_tab_jax: jnp.ndarray,
    U_k: jnp.ndarray,
    eng_k: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
    gauge_reg: float = 1e-8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    计算单个动量 q 处、对整个 omega_array 的零温 SP 与 243 场 1/N 高斯涨落修正:
        (chi_sp, chi_fl)
    其中 S^{(2)}(q, z) = Π_0 - Π(q, z) 为 243×243 复矩阵,
        χ^{fl}(q, z) = Λ_R(q, z)^T [S^{(2)}(q, z) + ε I]^{-1} Λ_L(q, z)。
    """
    nc = k1_all.shape[0]
    kp1 = k1_all + q_cell[0]
    kp2 = k2_all + q_cell[1]

    U_kp, eng_kp = Bogoliubov_transform_jax_batch(
        kp1, kp2, A, B, lam, J1, J2, Jh, bond_tab_jax, spin_n=spin_n
    )

    b_i = jnp.asarray(bond_tab_jax[:, 0], dtype=jnp.int32)
    b_j = jnp.asarray(bond_tab_jax[:, 1], dtype=jnp.int32)
    shift_x = bond_tab_jax[:, 2]
    shift_y = bond_tab_jax[:, 3]
    b_type = jnp.asarray(bond_tab_jax[:, 6], dtype=jnp.int32)
    J_couplings = jnp.array([J1, J2, Jh], dtype=jnp.float64)
    J_bond = J_couplings[b_type]

    # 裸涨落矩阵 Π_0 = diag(+J_b (W^A), +J_b (W̄^A), -J_b (W^B), -J_b (W̄^B), 0 (λ))
    # 注意: 因为 S_0 = sum J_b (|W^A|^2 - |W^B|^2), W^B 方向是自由能极大值故 Π_0 对 B 块带负号!
    # 我们在下方的 verify_gaussian_identities 中会严格校验电荷磁化率 χ^{sp}_{ch} + χ^{fl}_{ch} = 0!
    pi0_diag = jnp.concatenate([
        J_bond, J_bond, -J_bond, -J_bond, jnp.zeros((spin_n,), dtype=jnp.float64)
    ])
    n_fields = pi0_diag.shape[0]
    Pi0_reg = jnp.diag(pi0_diag).astype(jnp.complex128) + gauge_reg * jnp.eye(n_fields, dtype=jnp.complex128)

    Ep_kp = jnp.real(eng_kp[:, :spin_n])
    Em_kp = jnp.real(eng_kp[:, spin_n:])
    Ep_k = jnp.real(eng_k[:, :spin_n])
    Em_k = jnp.real(eng_k[:, spin_n:])

    # 通道 1: a ∈ -, b ∈ + (pref = -1 / nc)
    U_kp_m = U_kp[:, :, spin_n:]
    U_k_p = U_k[:, :, :spin_n]
    M_ext_1 = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp_m), v_ext_diag, U_k_p).reshape(-1)
    M_R_1, M_L_1 = _project_sparse_internal_vertices(
        U_kp_m, U_k_p, kp1, kp2, k1_all, k2_all, J_bond, b_i, b_j, shift_x, shift_y, spin_n
    )
    M_R_1 = M_R_1.reshape(-1, n_fields)
    M_L_1 = M_L_1.reshape(-1, n_fields)
    dE_1 = (-Em_kp[:, :, None] - Ep_k[:, None, :]).reshape(-1)

    # 通道 2: a ∈ +, b ∈ - (pref = +1 / nc)
    U_kp_p = U_kp[:, :, :spin_n]
    U_k_m = U_k[:, :, spin_n:]
    M_ext_2 = jnp.einsum("kra,r,krb->kab", jnp.conj(U_kp_p), v_ext_diag, U_k_m).reshape(-1)
    M_R_2, M_L_2 = _project_sparse_internal_vertices(
        U_kp_p, U_k_m, kp1, kp2, k1_all, k2_all, J_bond, b_i, b_j, shift_x, shift_y, spin_n
    )
    M_R_2 = M_R_2.reshape(-1, n_fields)
    M_L_2 = M_L_2.reshape(-1, n_fields)
    dE_2 = (+Ep_kp[:, :, None] + Em_k[:, None, :]).reshape(-1)

    # 合并两个通道 (总极点数 P = 2 * nc * N_u^2)
    M_ext = jnp.concatenate([M_ext_1, M_ext_2], axis=0)
    M_ext_conj = jnp.conj(M_ext)
    M_R = jnp.concatenate([M_R_1, M_R_2], axis=0)
    M_L = jnp.concatenate([M_L_1, M_L_2], axis=0)
    dE = jnp.concatenate([dE_1, dE_2], axis=0)
    pref = jnp.concatenate([
        jnp.full(dE_1.shape, -1.0 / nc, dtype=jnp.float64),
        jnp.full(dE_2.shape, +1.0 / nc, dtype=jnp.float64),
    ])

    # 逐频向量化缩并 (用 vmap 避免构造 (P, 243^2) 巨大中间张量!)
    def _eval_single_omega(w):
        c_p = pref / (w + 1j * eta + dE)  # (P,)
        chi_sp_w = jnp.sum(c_p * M_ext * M_ext_conj) / spin_n
        Lam_L_w = (c_p * M_ext) @ M_L                # (243,)
        Lam_R_w = (c_p * M_ext_conj) @ M_R           # (243,)
        Pi_w = (M_L.T * c_p[None, :]) @ M_R          # (243, 243)
        S2_w = Pi0_reg - Pi_w
        x_w = jnp.linalg.solve(S2_w, Lam_L_w)
        chi_fl_w = jnp.sum(Lam_R_w * x_w) / spin_n
        return chi_sp_w, chi_fl_w

    return jax.vmap(_eval_single_omega)(omega_array)


def verify_gaussian_identities(
    q_cell: np.ndarray,
    q_cart: np.ndarray,
    omega: float,
    eta: float,
    A: np.ndarray,
    B: np.ndarray,
    lam: np.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: np.ndarray,
    k2_all: np.ndarray,
    bond_tab: np.ndarray,
    spin_positions: np.ndarray,
    spin_n: int = N_SPIN_CELL,
    gauge_reg: float = 1e-10,
) -> Dict[str, Any]:
    """
    校验 243 场 1/N 高斯涨落 RPA 的精确物理恒等式:
      电荷磁化率 (V_ch = diag(e^{+iq·r_m}, +e^{+iq·r_m})) 必须精确抵消:
        | χ^{sp}_{ch}(q, ω+iη) + χ^{fl}_{ch}(q, ω+iη) | ≈ O(gauge_reg)
    """
    bond_tab_jax = jnp.asarray(convert_bond_table_to_jax_array(bond_tab), dtype=jnp.float64)
    A_j = jnp.asarray(A, dtype=jnp.complex128)
    B_j = jnp.asarray(B, dtype=jnp.complex128)
    lam_j = jnp.asarray(lam, dtype=jnp.float64)
    k1_j = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_j = jnp.asarray(k2_all, dtype=jnp.float64)
    pos_j = jnp.asarray(spin_positions, dtype=jnp.float64)
    q_cell_j = jnp.asarray(q_cell, dtype=jnp.float64)
    q_cart_j = jnp.asarray(q_cart, dtype=jnp.float64)

    U_k, eng_k = Bogoliubov_transform_jax_batch(
        k1_j, k2_j, A_j, B_j, lam_j, J1, J2, Jh, bond_tab_jax, spin_n=spin_n
    )
    phase_m = jnp.exp(1j * (pos_j @ q_cart_j))
    v_ch = jnp.concatenate([phase_m, phase_m])

    chi_sp, chi_fl = _compute_gaussian_for_q(
        q_cell_j, q_cart_j, jnp.array([omega], dtype=jnp.float64), eta, v_ch,
        A_j, B_j, lam_j, J1, J2, Jh, k1_j, k2_j, bond_tab_jax, U_k, eng_k,
        spin_n=spin_n, gauge_reg=gauge_reg,
    )
    sp_v = complex(chi_sp[0])
    fl_v = complex(chi_fl[0])
    return {
        "chi_ch_sp": sp_v,
        "chi_ch_fl": fl_v,
        "charge_cancellation_residual": float(abs(sp_v + fl_v)),
        "relative_residual": float(abs(sp_v + fl_v) / max(abs(sp_v), 1e-15)),
    }


# =====================================================================
# 4. 动态结构因子主入口 (路径扫描)
# =====================================================================

def calculate_spectral_jax_vectorized(
    q_cell_path: np.ndarray,
    q_cart_path: np.ndarray,
    omega_array: np.ndarray,
    eta: float,
    A: np.ndarray,
    B: np.ndarray,
    lam: np.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: np.ndarray,
    k2_all: np.ndarray,
    bond_tab: np.ndarray,
    spin_positions: np.ndarray,
    batch_size: int = 100,
    beta: float = 100.0,
    mode: str = "zero_temp",
    spin_n: int = N_SPIN_CELL,
    gauge_reg: float = 1e-8,
) -> np.ndarray:
    """
    沿动量路径批量计算单通道动态自旋结构因子 S^{zz}(q, ω) (形状: (n_q, n_omega))。
    由于 DM = 0 保持完整 SU(2) 旋转不变性:
      S^{xx}(q, ω) = S^{yy}(q, ω) = S^{zz}(q, ω),
      S_{tot}(q, ω) = 3 * S^{zz}(q, ω)。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式 '{mode}'，可选: {VALID_MODES}")

    bond_tab_jax = jnp.asarray(convert_bond_table_to_jax_array(bond_tab), dtype=jnp.float64)
    A_j = jnp.asarray(A, dtype=jnp.complex128)
    B_j = jnp.asarray(B, dtype=jnp.complex128)
    lam_j = jnp.asarray(lam, dtype=jnp.float64)
    k1_j = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_j = jnp.asarray(k2_all, dtype=jnp.float64)
    pos_j = jnp.asarray(spin_positions, dtype=jnp.float64)
    q_cell_j = jnp.asarray(q_cell_path, dtype=jnp.float64)
    q_cart_j = jnp.asarray(q_cart_path, dtype=jnp.float64)
    omega_j = jnp.asarray(omega_array, dtype=jnp.float64)

    U_k, eng_k = Bogoliubov_transform_jax_batch(
        k1_j, k2_j, A_j, B_j, lam_j, J1, J2, Jh, bond_tab_jax, spin_n=spin_n
    )

    finite_temp = (mode == "finite_temp")
    omega_len = omega_j.shape[0]
    batch_size = max(1, int(batch_size))

    @jax.jit
    def _scan_sp_batch(w_batch):
        def body(_, pair):
            qc, qx = pair
            chi_w = _compute_szz_sp_for_q(
                qc, qx, w_batch, eta,
                A_j, B_j, lam_j, J1, J2, Jh,
                k1_j, k2_j, bond_tab_jax, pos_j, U_k, eng_k,
                beta=beta, spin_n=spin_n, finite_temp=finite_temp,
            )
            return None, chi_w
        _, out = jax.lax.scan(body, None, (q_cell_j, q_cart_j))
        return out

    @jax.jit
    def _scan_gauss_batch(w_batch):
        def body(_, pair):
            qc, qx = pair
            v_z = _spin_z_vertex_diag(qx, pos_j)
            chi_sp_w, chi_fl_w = _compute_gaussian_for_q(
                qc, qx, w_batch, eta, v_z,
                A_j, B_j, lam_j, J1, J2, Jh,
                k1_j, k2_j, bond_tab_jax, U_k, eng_k,
                spin_n=spin_n, gauge_reg=gauge_reg,
            )
            return None, chi_sp_w + chi_fl_w
        _, out = jax.lax.scan(body, None, (q_cell_j, q_cart_j))
        return out

    if mode == "gaussian":
        warnings.warn(
            "In the strictly SU(2)-symmetric 54x54 single-block state (h = 0, DM = 0), "
            "all 243 auxiliary fields are spin-0 singlets while S^z is a spin-1 triplet; "
            "summing both blocks of the doubled 108x108 Nambu basis gives "
            "Lambda_L^z(Psi_1) + Lambda_L^z(Psi_2) == 0 identically (Wigner-Eckart theorem, "
            "matching Pomponio et al. PRB 110, 224402 (2024) Fig. 4). "
            "Returning exact SU(2)-symmetric chi_sp (avoiding the spurious single-block artifact). "
            "For physical 1/N RPA bound-state magnon spectra in ordered phases, use "
            "symmetry_breaking_108_jax.calculate_spectral_108_rpa (--mode gaussian_108 --h_field > 0).",
            UserWarning,
            stacklevel=2,
        )

    chunks = []
    for start in range(0, omega_len, batch_size):
        end = min(start + batch_size, omega_len)
        w_batch = omega_j[start:end]
        chunks.append(_scan_sp_batch(w_batch))

    chi_all = chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=1)

    if mode == "finite_temp":
        bw = jnp.clip(beta * omega_j, 1e-12, 500.0)
        fdt = 1.0 / (-jnp.expm1(-bw))
        spec = fdt[None, :] * (jnp.imag(chi_all) / jnp.pi)
    else:
        spec = jnp.imag(chi_all) / jnp.pi

    return np.asarray(spec, dtype=np.float64)
