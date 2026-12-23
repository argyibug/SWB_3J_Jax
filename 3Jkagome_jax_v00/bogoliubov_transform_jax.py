"""
27-site 3J Kagome Colpa Bogoliubov 变换与自洽场求值模块 (JAX 版本)

支持:
- 任意原胞自旋数 spin_n (默认 27, BdG 维度 2*spin_n = 54)
- 零温 (T=0) 与有限温 (T=1/beta > 0) 的局域玻色数 <n_i>、键场 (A_b, B_b) 及自由能
- 对偶凸目标 -F(λ) 关于 27 个局域拉格朗日乘子 λ_i 的精确解析 27×27 Hessian 矩阵
"""

from functools import partial
from typing import Tuple
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from Hamiltonian_jax import Ham_jax, add_lambda_diag_jax


@partial(jax.jit, static_argnames=("spin_n",))
def bogoliubov_single_k(H_k: jnp.ndarray, spin_n: int = 27) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    对单个 k 点的 2N_u × 2N_u 正定厄米矩阵 H_k 执行 Colpa 准幺正 Bogoliubov 变换:
        U^H g U = g,   U^H H_k U = diag(ek),   ek > 0
    其中 g = diag(+1_{N_u}, -1_{N_u})。

    若 H_k 非正定，Cholesky 返回 NaN，调用方据此安全判定正定性边界。
    """
    g_vec = jnp.concatenate(
        [jnp.ones((spin_n,), dtype=jnp.float64), -jnp.ones((spin_n,), dtype=jnp.float64)]
    )
    # H_k = L L^H = R^H R, 其中 R = L^H 为上三角矩阵
    L = jnp.linalg.cholesky(H_k)
    R = jnp.conj(L.T)

    # K = R g R^H (严格厄米化以抑制浮点舍入误差)
    K = (R * g_vec[None, :]) @ L
    K = 0.5 * (K + jnp.conj(K.T))

    # 降序排列: 前 N_u 个正特征值对应粒子态, 后 N_u 个负特征值对应空穴态
    w_asc, v_asc = jnp.linalg.eigh(K)
    w = w_asc[::-1]
    v = v_asc[:, ::-1]

    ek = g_vec * w  # 全为正的准粒子能量 (2*spin_n,)
    rhs = v * jnp.sqrt(jnp.maximum(ek, 0.0))[None, :]
    # 解上三角线性方程 R @ U = rhs (比 inv(R) @ rhs 更快且更稳定)
    Ubov = solve_triangular(R, rhs, lower=False)
    return Ubov, ek


@partial(jax.jit, static_argnames=("spin_n",))
def bogoliubov_from_H_batch(H: jnp.ndarray, spin_n: int = 27) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """批量对 H (nk, 2*spin_n, 2*spin_n) 执行 Colpa Bogoliubov 变换。"""
    return jax.vmap(lambda H_k: bogoliubov_single_k(H_k, spin_n=spin_n))(H)


@partial(jax.jit, static_argnames=("spin_n",))
def Bogoliubov_transform_jax_batch(
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    bond_tab: jnp.ndarray,
    spin_n: int = 27,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """构建 H(k) 并批量执行 Colpa Bogoliubov 变换，返回 (Ubov, ek)。"""
    H = Ham_jax(k1, k2, A, B, lam, J1, J2, Jh, bond_tab, spin_n=spin_n)
    return bogoliubov_from_H_batch(H, spin_n=spin_n)


def Bogoliubov_transform_2_jax(
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    bond_tab: jnp.ndarray,
    spin_n: int = 27,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """兼容包装函数：确保输入为 1D JAX 数组后执行批量 Bogoliubov 变换。"""
    k1_arr = jnp.atleast_1d(jnp.asarray(k1, dtype=jnp.float64))
    k2_arr = jnp.atleast_1d(jnp.asarray(k2, dtype=jnp.float64))
    return Bogoliubov_transform_jax_batch(
        k1_arr, k2_arr, A, B, lam, J1, J2, Jh, bond_tab, spin_n=spin_n
    )


@partial(jax.jit, static_argnames=("spin_n",))
def Bogoliubov_constraint_jax_batch(
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    bond_tab: jnp.ndarray,
    spin_n: int = 27,
) -> jnp.ndarray:
    """返回所有 k 点上 H(k) 的最小本征值数组 (正定条件为 min > 0)。"""
    H = Ham_jax(k1, k2, A, B, lam, J1, J2, Jh, bond_tab, spin_n=spin_n)
    return jax.vmap(lambda H_k: jnp.min(jnp.linalg.eigvalsh(H_k)))(H)


def _thermal_weights_and_free_energy(
    ek: jnp.ndarray,
    beta: float,
    finite_temp: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    计算准粒子热占据权重 w = coth(beta*ek/2) 与每原胞玻色子自由能贡献 f_bos。
    """
    if finite_temp:
        x = jnp.maximum(0.5 * beta * jnp.real(ek), 1e-12)
        w = 1.0 / jnp.tanh(x)
        # (1/beta) * ln(2 sinh(x)) = (x + ln(1 - exp(-2x))) / beta (数值安全，避免 sinh 溢出)
        x_safe = jnp.minimum(x, 300.0)
        log2sinh = x + jnp.log(-jnp.expm1(-2.0 * x_safe))
        f_bos = jnp.mean(jnp.sum(log2sinh, axis=1)) / beta
    else:
        w = jnp.ones_like(ek, dtype=jnp.float64)
        f_bos = 0.5 * jnp.mean(jnp.sum(jnp.real(ek), axis=1))
    return w, f_bos


@partial(jax.jit, static_argnames=("spin_n", "finite_temp"))
def evaluate_density_and_dual_jax(
    H0: jnp.ndarray,
    lam: jnp.ndarray,
    target_n: float,
    beta: float = 100.0,
    spin_n: int = 27,
    finite_temp: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    在给定 H0 与局域拉格朗日乘子 lam 下计算:
      (dual_val, n_i, Ubov, ek, valid)
    其中:
      - dual_val = sum_i lam_i * (2S + 1) - f_bos(lam) 为关于 lam 的严格凸对偶目标函数
      - 梯度 d(dual_val)/d(lam_i) = 2S - n_i
      - valid: 标量 bool，指示 H(k) 严格正定且所有 ek > 1e-13 且无 NaN
    """
    H = add_lambda_diag_jax(H0, lam, spin_n=spin_n)
    Ubov, ek = bogoliubov_from_H_batch(H, spin_n=spin_n)
    w, f_bos = _thermal_weights_and_free_energy(ek, beta, finite_temp)

    abs2 = jnp.real(Ubov * jnp.conj(Ubov))  # (nk, 2*spin_n, 2*spin_n)
    P_diag = jnp.mean(jnp.sum(abs2 * w[:, None, :], axis=2), axis=0)  # (2*spin_n,)
    n_i = 0.5 * (P_diag[:spin_n] + P_diag[spin_n:] - 2.0)

    dual_val = jnp.sum(lam * (target_n + 1.0)) - f_bos
    valid = (
        jnp.all(jnp.isfinite(ek))
        & jnp.all(jnp.isfinite(n_i))
        & (jnp.min(ek) > 1e-13)
    )
    return dual_val, n_i, Ubov, ek, valid


@partial(jax.jit, static_argnames=("spin_n", "finite_temp"))
def compute_lambda_hessian_jax(
    Ubov: jnp.ndarray,
    ek: jnp.ndarray,
    beta: float = 100.0,
    spin_n: int = 27,
    finite_temp: bool = False,
) -> jnp.ndarray:
    """
    计算严格凸对偶目标 -F(λ) 关于 27 个局域 λ_i 的精确解析 27×27 Hessian 矩阵:
        H_{ij} = -∂<n_i>/∂λ_j  (正定实对称矩阵)

    同时支持零温 (T=0) 与有限温 (T=1/beta > 0)。
    """
    nk = Ubov.shape[0]
    Up = Ubov[:, :, :spin_n]   # (nk, 2N_u, N_u)
    Um = Ubov[:, :, spin_n:]   # (nk, 2N_u, N_u)
    Ep = jnp.real(ek[:, :spin_n])  # (nk, N_u)
    Em = jnp.real(ek[:, spin_n:])  # (nk, N_u)

    # 1. 粒子-空穴带间项 (a ∈ +, b ∈ -)
    # M_pm[k, i, a, b] = conj(Up[k, i, a])*Um[k, i, b] + conj(Up[k, N+i, a])*Um[k, N+i, b]
    M_pm = (
        jnp.conj(Up[:, :spin_n, :, None]) * Um[:, :spin_n, None, :]
        + jnp.conj(Up[:, spin_n:, :, None]) * Um[:, spin_n:, None, :]
    )  # (nk, N_u, N_u, N_u)
    denom_pm = jnp.maximum(Ep[:, :, None] + Em[:, None, :], 1e-13)

    if finite_temp:
        wp = 1.0 / jnp.tanh(jnp.maximum(0.5 * beta * Ep, 1e-12))
        wm = 1.0 / jnp.tanh(jnp.maximum(0.5 * beta * Em, 1e-12))
        weight_pm = (wp[:, :, None] + wm[:, None, :]) / denom_pm
    else:
        weight_pm = 2.0 / denom_pm

    M_pm_flat = jnp.transpose(M_pm, (1, 0, 2, 3)).reshape(spin_n, -1)
    w_pm_flat = weight_pm.reshape(-1)
    Hess = (1.0 / nk) * jnp.real((M_pm_flat * w_pm_flat[None, :]) @ jnp.conj(M_pm_flat.T))

    # 2. 有限温下的同号能带内项 (a, b ∈ + 与 a, b ∈ -)
    if finite_temp:
        def _intraband_contrib(U_blk, E_blk, w_blk):
            M_blk = (
                jnp.conj(U_blk[:, :spin_n, :, None]) * U_blk[:, :spin_n, None, :]
                + jnp.conj(U_blk[:, spin_n:, :, None]) * U_blk[:, spin_n:, None, :]
            )
            dE = E_blk[:, :, None] - E_blk[:, None, :]
            dw = w_blk[:, None, :] - w_blk[:, :, None]
            # 对角或近简并处平滑过渡到极限 -w'(E) = beta / (2 sinh^2(beta E / 2))
            x = jnp.clip(0.5 * beta * E_blk, 1e-12, 300.0)
            sinh_x = jnp.sinh(x)
            diag_lim = 0.5 * beta / jnp.maximum(sinh_x * sinh_x, 1e-30)
            lim_mat = 0.5 * (diag_lim[:, :, None] + diag_lim[:, None, :])
            ratio = jnp.where(
                jnp.abs(dE) > 1e-8,
                dw / jnp.where(jnp.abs(dE) > 1e-8, dE, 1.0),
                lim_mat,
            )
            w_intra = 0.5 * jnp.maximum(ratio, 0.0)
            M_flat = jnp.transpose(M_blk, (1, 0, 2, 3)).reshape(spin_n, -1)
            return (1.0 / nk) * jnp.real((M_flat * w_intra.reshape(-1)[None, :]) @ jnp.conj(M_flat.T))

        Hess = Hess + _intraband_contrib(Up, Ep, wp) + _intraband_contrib(Um, Em, wm)

    return 0.5 * (Hess + Hess.T)


@partial(jax.jit, static_argnames=("spin_n", "finite_temp"))
def saddle_point_sum_jax(
    Ubov: jnp.ndarray,
    ek: jnp.ndarray,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    bond_tab: jnp.ndarray,
    spin_n: int = 27,
    beta: float = 100.0,
    finite_temp: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    由当前 Bogoliubov 矩阵 Ubov 与能谱 ek 一次性计算全部 27 个格点的局域玻色数 n_i，
    以及 54 条无向键的自洽场 (A_new, B_new)。

    与严格 Hellmann-Feynman 导数等价:
      n_i   = <b†_{i↑} b_{i↑} + b†_{i↓} b_{i↓}>
      A_b   = <Â_{ij}> = (1/4 N_c) sum_k [ e^{-ik·R_b} P_{i, N+j} - e^{+ik·R_b} P_{j, N+i} ]
      B_b   = <B̂_{ij}> = (1/4 N_c) sum_k [ e^{+ik·R_b} P_{j, i}   + e^{-ik·R_b} P_{N+i, N+j} ]
    其中 P(k) = U(k) diag(w_k) U(k)^H。
    """
    w, _ = _thermal_weights_and_free_energy(ek, beta, finite_temp)
    # 热加权关联矩阵 P(k) = U(k) diag(w_k) U(k)^H: (nk, 2*spin_n, 2*spin_n)
    P = jnp.einsum("kac,kc,kbc->kab", Ubov, w, jnp.conj(Ubov))

    P_diag = jnp.real(jnp.mean(jnp.diagonal(P, axis1=1, axis2=2), axis=0))
    n_i = 0.5 * (P_diag[:spin_n] + P_diag[spin_n:] - 2.0)

    b_i = jnp.asarray(bond_tab[:, 0], dtype=jnp.int32)
    b_j = jnp.asarray(bond_tab[:, 1], dtype=jnp.int32)
    shift_x = bond_tab[:, 2]
    shift_y = bond_tab[:, 3]

    kr = k1[:, None] * shift_x[None, :] + k2[:, None] * shift_y[None, :]
    e_p = jnp.exp(1j * kr)
    e_m = jnp.conj(e_p)

    P_ji = P[:, b_j, b_i]
    P_dn_ij = P[:, spin_n + b_i, spin_n + b_j]
    P_i_dnj = P[:, b_i, spin_n + b_j]
    P_j_dni = P[:, b_j, spin_n + b_i]

    B_new = 0.25 * jnp.mean(e_p * P_ji + e_m * P_dn_ij, axis=0)
    A_new = 0.25 * jnp.mean(e_m * P_i_dnj - e_p * P_j_dni, axis=0)
    return n_i, A_new, B_new
