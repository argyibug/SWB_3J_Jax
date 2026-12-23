"""
27-site 3J Kagome 216-Bond-Mode 1/N Gaussian Fluctuation Energy Module (JAX)

Computes the zero-temperature one-loop 1/N Gaussian fluctuation ground-state
energy density correction from all 4 * N_b = 216 bond fluctuation modes
(delta W^A_b, delta Wbar^A_b, delta W^B_b, delta Wbar^B_b) via Gauss-Legendre
quadrature along the imaginary Matsubara frequency axis:

    eps_1_raw = (1 / N_sites) sum_{q in RBZ}
                int_0^inf (dOmega / 2pi) Re ln det [I_216 - Pi0^{-1} Pi_bond(q, i*Omega)]

    eps_1_reg = eps_1_raw + (1 / (4 * N_spin)) sum_{b=0}^{53} J_b
              = eps_1_raw + (J1 + J2 + Jh) / 6

where the ansatz-independent constant +(J1 + J2 + Jh) / 6 removes the
continuous-time path-integral equal-time commutator shift of the two-channel
A+B decoupling (S_i . S_j = :B^dag B: - A^dag A), and Lagrange multiplier
fluctuations delta lambda_m are excluded following Dey et al. (PRB 2024) to
avoid temporal gauge zero modes in the Matsubara determinant.

Peak GPU VRAM is bounded below ~100 MiB via frequency-level jax.lax.scan.
"""

from functools import partial
from typing import Dict, Any, Tuple
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from IO import N_SPIN_CELL, N_BOND_CELL, convert_bond_table_to_jax_array
from bogoliubov_transform_jax import Bogoliubov_transform_jax_batch
from spectral_calculation_jax import _project_sparse_internal_vertices


def make_matsubara_quadrature(
    n_quad: int = 24,
    omega_scale: float = 2.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Construct Gauss-Legendre quadrature nodes and weights for int_0^inf dOmega
    via the tangent map Omega = omega_scale * tan(theta), theta in (0, pi/2).
    """
    x, w = np.polynomial.legendre.leggauss(int(n_quad))
    theta = 0.25 * np.pi * (x + 1.0)
    dtheta = 0.25 * np.pi * w
    omega = float(omega_scale) * np.tan(theta)
    domega = float(omega_scale) * dtheta / (np.cos(theta) ** 2)
    return jnp.asarray(omega, dtype=jnp.float64), jnp.asarray(domega, dtype=jnp.float64)


@partial(jax.jit, static_argnames=("spin_n", "n_bond"))
def _single_q_bond_logdet_integral(
    q_cell: jnp.ndarray,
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
    om_grid: jnp.ndarray,
    dom_grid: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
    n_bond: int = N_BOND_CELL,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Evaluate int_0^inf (dOmega / 2pi) Re ln det [I - Pi0^{-1} Pi(q, i*Omega)]
    for a single momentum q_cell using both 216 (A+B) and 108 (A-only) blocks.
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
    J_bond = jnp.array([J1, J2, Jh], dtype=jnp.float64)[b_type]

    # Bare Pi0 diagonal for 216 bond fields: (+J_b, +J_b, -J_b, -J_b)
    inv_pi0_216 = jnp.concatenate([1.0 / J_bond, 1.0 / J_bond, -1.0 / J_bond, -1.0 / J_bond])
    inv_pi0_108 = inv_pi0_216[: 2 * n_bond]

    Ep_kp = jnp.real(eng_kp[:, :spin_n])
    Em_kp = jnp.real(eng_kp[:, spin_n:])
    Ep_k = jnp.real(eng_k[:, :spin_n])
    Em_k = jnp.real(eng_k[:, spin_n:])

    # Channel 1: a in -, b in + (pref = -1/nc, dE = -(Em_kp + Ep_k))
    U_kp_m, U_k_p = U_kp[:, :, spin_n:], U_k[:, :, :spin_n]
    M_R_1, M_L_1 = _project_sparse_internal_vertices(
        U_kp_m, U_k_p, kp1, kp2, k1_all, k2_all, J_bond, b_i, b_j, shift_x, shift_y, spin_n
    )
    M_R_1 = M_R_1[..., : 4 * n_bond].reshape(-1, 4 * n_bond)
    M_L_1 = M_L_1[..., : 4 * n_bond].reshape(-1, 4 * n_bond)
    dE_1 = (-Em_kp[:, :, None] - Ep_k[:, None, :]).reshape(-1)

    # Channel 2: a in +, b in - (pref = +1/nc, dE = +(Ep_kp + Em_k))
    U_kp_p, U_k_m = U_kp[:, :, :spin_n], U_k[:, :, spin_n:]
    M_R_2, M_L_2 = _project_sparse_internal_vertices(
        U_kp_p, U_k_m, kp1, kp2, k1_all, k2_all, J_bond, b_i, b_j, shift_x, shift_y, spin_n
    )
    M_R_2 = M_R_2[..., : 4 * n_bond].reshape(-1, 4 * n_bond)
    M_L_2 = M_L_2[..., : 4 * n_bond].reshape(-1, 4 * n_bond)
    dE_2 = (+Ep_kp[:, :, None] + Em_k[:, None, :]).reshape(-1)

    M_R = jnp.concatenate([M_R_1, M_R_2], axis=0)
    M_L = jnp.concatenate([M_L_1, M_L_2], axis=0)
    dE = jnp.concatenate([dE_1, dE_2], axis=0)
    pref = jnp.concatenate([
        jnp.full(dE_1.shape, -1.0 / nc, dtype=jnp.float64),
        jnp.full(dE_2.shape, +1.0 / nc, dtype=jnp.float64),
    ])

    eye216 = jnp.eye(4 * n_bond, dtype=jnp.complex128)
    eye108 = jnp.eye(2 * n_bond, dtype=jnp.complex128)

    def _scan_body(acc, pair):
        Om, dOm = pair
        c_p = pref / (1j * Om + dE)
        Pi_216 = (M_L.T * c_p[None, :]) @ M_R
        M216 = eye216 - inv_pi0_216[:, None] * Pi_216
        _, ld216 = jnp.linalg.slogdet(M216)

        M108 = eye108 - inv_pi0_108[:, None] * Pi_216[: 2 * n_bond, : 2 * n_bond]
        _, ld108 = jnp.linalg.slogdet(M108)

        w = dOm / (2.0 * jnp.pi)
        e216, e108 = acc
        return (e216 + w * jnp.real(ld216), e108 + w * jnp.real(ld108)), None

    (e216, e108), _ = jax.lax.scan(_scan_body, (0.0, 0.0), (om_grid, dom_grid))
    return e216, e108


def compute_1overN_energy_correction(
    A: np.ndarray,
    B: np.ndarray,
    lam: np.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: np.ndarray,
    k2_all: np.ndarray,
    bond_tab: np.ndarray,
    n_quad: int = 24,
    omega_scale: float = 2.0,
    spin_n: int = N_SPIN_CELL,
) -> Dict[str, Any]:
    """
    Compute the 216-bond-mode (A+B) 1/N Gaussian fluctuation ground-state energy
    density correction on the 27-site 3J kagome supercell.

    Returns a dictionary containing:
      - energy_sp            : saddle-point mean-field energy density E_0 / N
      - eps1_216_raw         : raw Matsubara determinant integral (216 bond modes)
      - ordering_constant    : exact two-channel ordering shift (1/(4 N_u)) sum_b J_b
      - eps1_216_reg         : regularized 1/N fluctuation energy eps1_216_raw + ordering_constant
      - energy_total_1overN  : E_0 / N + eps1_216_reg
      - eps1_108_raw         : A-only 108-mode raw integral (diagnostic)
      - n_quad, omega_scale  : quadrature settings
    """
    bond_tab_num = convert_bond_table_to_jax_array(bond_tab)
    n_bond = int(bond_tab_num.shape[0])
    bt_j = jnp.asarray(bond_tab_num, dtype=jnp.float64)
    A_j = jnp.asarray(A, dtype=jnp.complex128)
    B_j = jnp.asarray(B, dtype=jnp.complex128)
    lam_j = jnp.asarray(lam, dtype=jnp.float64)
    k1_j = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_j = jnp.asarray(k2_all, dtype=jnp.float64)

    om_g, dom_g = make_matsubara_quadrature(n_quad=n_quad, omega_scale=omega_scale)
    U_k, eng_k = Bogoliubov_transform_jax_batch(
        k1_j, k2_j, A_j, B_j, lam_j, float(J1), float(J2), float(Jh), bt_j, spin_n=spin_n
    )

    nc = int(k1_j.shape[0])
    n_sites = spin_n * nc
    e216_sum = 0.0
    e108_sum = 0.0
    for iq in range(nc):
        qc = jnp.array([k1_all[iq], k2_all[iq]], dtype=jnp.float64)
        e216_q, e108_q = _single_q_bond_logdet_integral(
            qc, A_j, B_j, lam_j, float(J1), float(J2), float(Jh),
            k1_j, k2_j, bt_j, U_k, eng_k, om_g, dom_g,
            spin_n=spin_n, n_bond=n_bond,
        )
        e216_sum += float(e216_q)
        e108_sum += float(e108_q)

    b_type = bond_tab_num[:, 6].astype(int)
    J_bond = np.array([float(J1), float(J2), float(Jh)], dtype=np.float64)[b_type]
    energy_sp = float(np.sum(J_bond * (np.abs(B) ** 2 - np.abs(A) ** 2)) / spin_n)
    ordering_const = float(np.sum(J_bond) / (4.0 * spin_n))

    eps1_216_raw = e216_sum / n_sites
    eps1_216_reg = eps1_216_raw + ordering_const
    return {
        "energy_sp": energy_sp,
        "eps1_216_raw": eps1_216_raw,
        "ordering_constant": ordering_const,
        "eps1_216_reg": eps1_216_reg,
        "energy_total_1overN": energy_sp + eps1_216_reg,
        "eps1_108_raw": e108_sum / n_sites,
        "n_quad": int(n_quad),
        "omega_scale": float(omega_scale),
    }
