"""
27-site 3J Kagome Schwinger Boson BdG 哈密顿量模块 (JAX 向量化版本, DM = 0)

在实验室自旋参考系 (DM = 0, SU(2) 守恒) 下，使用 2N_u = 54 维 Nambu 旋量基矢:
    Ψ(k) = (b_{k,0,↑}, ..., b_{k,26,↑}, b†_{-k,0,↓}, ..., b†_{-k,26,↓})^T

对应的 54×54 厄米 BdG 矩阵为:
    H_BdG(k) = [[ Λ + B(k),       A(k)      ],
                [ A†(k),      Λ + B^T(-k)   ]]

其中:
- Λ = diag(λ_0, ..., λ_26): 27 个独立局域拉格朗日乘子 (自动区分六角环格点与桥接格点)
- 对每条无向键 b = (i -> j, R_b) 及耦合 J_b ∈ {J1, J2, Jh}:
    B_{ij}(k)      += +0.5 * J_b * B_b^* * exp(+i k·R_b)
    B_{ji}(k)      += +0.5 * J_b * B_b   * exp(-i k·R_b)
    [B^T(-k)]_{ij} += +0.5 * J_b * B_b   * exp(+i k·R_b)
    [B^T(-k)]_{ji} += +0.5 * J_b * B_b^* * exp(-i k·R_b)
    A_{ij}(k)      += -0.5 * J_b * A_b   * exp(+i k·R_b)
    A_{ji}(k)      += +0.5 * J_b * A_b   * exp(-i k·R_b)

Author: Modified for 27-site 3J Kagome SBMFT
"""

from functools import partial
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("spin_n",))
def build_H0_jax(
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    J_couplings: jnp.ndarray,
    bond_tab: jnp.ndarray,
    spin_n: int = 27,
) -> jnp.ndarray:
    """
    向量化构建不含局域化学势 Λ 的 2N_u × 2N_u 键哈密顿量 H0(k) (形状: (nk, 2*spin_n, 2*spin_n))。

    Parameters:
    -----------
    k1, k2 : jnp.ndarray, shape (nk,)
        超胞投影动量 (k·A1, k·A2)
    A, B : jnp.ndarray, shape (n_bond,), complex128
        每条无向键的配对场 A_b = <Â_ij> 与跃迁场 B_b = <B̂_ij>
    J_couplings : jnp.ndarray, shape (3,), float64
        交换耦合 [J1, J2, Jh]
    bond_tab : jnp.ndarray, shape (n_bond, 7), float64
        键表 [i, j, shift_x, shift_y, rij_x, rij_y, bond_type]
    spin_n : int
        磁原胞自旋数 (默认 27)
    """
    nk = k1.shape[0]
    b_i = jnp.asarray(bond_tab[:, 0], dtype=jnp.int32)
    b_j = jnp.asarray(bond_tab[:, 1], dtype=jnp.int32)
    shift_x = bond_tab[:, 2]
    shift_y = bond_tab[:, 3]
    b_type = jnp.asarray(bond_tab[:, 6], dtype=jnp.int32)

    J_bond = J_couplings[b_type]  # (n_bond,)

    # 胞周期傅里叶相位 exp(i * (k1 * shift_x + k2 * shift_y)): (nk, n_bond)
    kr = k1[:, None] * shift_x[None, :] + k2[:, None] * shift_y[None, :]
    e_p = jnp.exp(1j * kr)
    e_m = jnp.conj(e_p)

    # 跃迁矩阵元 (↑ 块与 ↓ 空穴块)
    val_B_ij = 0.5 * J_bond[None, :] * jnp.conj(B)[None, :] * e_p
    val_B_ji = jnp.conj(val_B_ij)
    val_Bdn_ij = 0.5 * J_bond[None, :] * B[None, :] * e_p
    val_Bdn_ji = jnp.conj(val_Bdn_ij)

    # 配对矩阵元 (右上块 A(k), 满足 A^T(-k) = -A(k))
    val_A_ij = -0.5 * J_bond[None, :] * A[None, :] * e_p
    val_A_ji = +0.5 * J_bond[None, :] * A[None, :] * e_m

    Bmat = jnp.zeros((nk, spin_n, spin_n), dtype=jnp.complex128)
    Bmat = Bmat.at[:, b_i, b_j].add(val_B_ij)
    Bmat = Bmat.at[:, b_j, b_i].add(val_B_ji)

    Bmat_dn = jnp.zeros((nk, spin_n, spin_n), dtype=jnp.complex128)
    Bmat_dn = Bmat_dn.at[:, b_i, b_j].add(val_Bdn_ij)
    Bmat_dn = Bmat_dn.at[:, b_j, b_i].add(val_Bdn_ji)

    Amat = jnp.zeros((nk, spin_n, spin_n), dtype=jnp.complex128)
    Amat = Amat.at[:, b_i, b_j].add(val_A_ij)
    Amat = Amat.at[:, b_j, b_i].add(val_A_ji)

    H0 = jnp.zeros((nk, 2 * spin_n, 2 * spin_n), dtype=jnp.complex128)
    H0 = H0.at[:, :spin_n, :spin_n].set(Bmat)
    H0 = H0.at[:, spin_n:, spin_n:].set(Bmat_dn)
    H0 = H0.at[:, :spin_n, spin_n:].set(Amat)
    H0 = H0.at[:, spin_n:, :spin_n].set(jnp.conj(jnp.swapaxes(Amat, 1, 2)))
    return H0


@partial(jax.jit, static_argnames=("spin_n",))
def add_lambda_diag_jax(H0: jnp.ndarray, lam: jnp.ndarray, spin_n: int = 27) -> jnp.ndarray:
    """将 27 个局域拉格朗日乘子 λ 叠加到 H0(k) 的对角元上。"""
    diag_vals = jnp.concatenate([lam, lam]).astype(jnp.complex128)
    idx = jnp.arange(2 * spin_n)
    return H0.at[:, idx, idx].add(diag_vals[None, :])


@partial(jax.jit, static_argnames=("spin_n",))
def Ham_jax(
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
    """
    构建完整的 27-site 3J kagome BdG 哈密顿量矩阵 H(k) (形状: (nk, 2*spin_n, 2*spin_n))。
    """
    J_couplings = jnp.array([J1, J2, Jh], dtype=jnp.float64)
    H0 = build_H0_jax(k1, k2, A, B, J_couplings, bond_tab, spin_n=spin_n)
    return add_lambda_diag_jax(H0, lam, spin_n=spin_n)
