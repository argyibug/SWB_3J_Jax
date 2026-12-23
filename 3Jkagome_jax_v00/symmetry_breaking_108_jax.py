"""
27-site 3J Kagome 108x108 Doubled-Nambu Symmetry-Breaking (h > 0) BdG Solver
and Full 243-Field 1/N Gaussian RPA Spectral Engine (JAX)

Basis ordering (Colpa-standard [particles (54), holes (54)]):
    Phi(k) = (b_{k,0..26,up}, b_{k,0..26,dn}, b^dag_{-k,0..26,dn}, -b^dag_{-k,0..26,up})^T

Key properties:
  1. Paraunitary metric is simply g_108 = diag(+I_54, -I_54), reusing Colpa solver directly.
  2. At h = 0, H_108(k) decouples into two identical 54x54 copies on
       Block 1 = {0..26, 54..80}   (b_up, b^dag_dn)
       Block 2 = {27..53, 81..107} (b_dn, -b^dag_up)
     matching the 54x54 solver to machine precision (< 1e-14).
  3. All three spin operators S^x, S^y, S^z have the unified block form:
       V^alpha(q) = 0.5 * diag( +sigma^alpha kron F(q), -sigma^alpha kron F(q) )
     where F(q) = diag(exp(+i q . r_m)), so at h = 0 the two blocks cancel identically
     in Lambda_L^alpha (exact Wigner-Eckart theorem: chi_fl^alpha == 0 at h = 0!).
  4. Adding a site-resolved symmetry-breaking Zeeman field H_h = -sum_m h_m . S_m
     (e.g. h_m = h * (sin phi_m, 0, cos phi_m) with h ~ 1/N_s) breaks SU(2) -> U(1),
     hybridizes Block 1 and Block 2, activates Lambda_L^{x,y,z} != 0, and enables the
     full 243-field 1/N Gaussian RPA magnon bound-state spectrum across all polarizations
     (S^{xx}, S^{yy}, S^{zz}, S_tot = S^{xx} + S^{yy} + S^{zz}) while preserving exact
     charge cancellation chi_ch^SP + chi_ch^fl = 0.
"""

from functools import partial
from typing import Any, Dict, Optional, Tuple
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from IO import (
    N_SPIN_CELL,
    N_BOND_CELL,
    KAGOME_SUBLATTICE_A,
    KAGOME_SUBLATTICE_B,
    KAGOME_SUBLATTICE_C,
    convert_bond_table_to_jax_array,
)
from Hamiltonian_jax import build_H0_jax
from bogoliubov_transform_jax import bogoliubov_from_H_batch
from saddle_point_optimization_jax import (
    _solve_classical_coplanar_angles,
    _AndersonAccelerator,
    build_initial_ansatz,
)
from spectral_calculation_jax import _project_sparse_internal_vertices


# =====================================================================
# 1. Site-Resolved Pinning Field Builder & 108x108 BdG Hamiltonian
# =====================================================================

def build_pinning_field(
    ansatz: str,
    J1: float,
    J2: float,
    Jh: float,
    bond_tab: np.ndarray,
    h_mag: float = 0.0,
    spin_n: int = N_SPIN_CELL,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct the site-resolved coplanar pinning field h_vec (shape: (27, 3))
    in the xz spin plane: h_m = h_mag * (sin phi_m, 0, cos phi_m),
    aligned with the coherent-state spinor convention z_m = sqrt(2S)(cos(phi_m/2), sin(phi_m/2))^T.

    Returns (h_vec, phi_angles).
    """
    if ansatz == "order13":
        J1_ref, J2_ref = (1.0, 0.3) if J1 >= J2 else (0.3, 1.0)
        phi, _ = _solve_classical_coplanar_angles(J1_ref, J2_ref, 1.0, bond_tab, n_spin=spin_n, seed=seed)
    elif ansatz == "q0":
        phi = np.zeros(spin_n, dtype=np.float64)
        phi[KAGOME_SUBLATTICE_A] = 0.0
        phi[KAGOME_SUBLATTICE_B] = 2.0 * np.pi / 3.0
        phi[KAGOME_SUBLATTICE_C] = 4.0 * np.pi / 3.0
    elif ansatz == "sqrt3":
        b_i = bond_tab[:, 0].astype(int)
        b_j = bond_tab[:, 1].astype(int)
        adj = [[] for _ in range(spin_n)]
        for i, j in zip(b_i, b_j):
            adj[i].append(j)
            adj[j].append(i)
        col = [-1] * spin_n
        col[0], col[1], col[2] = 0, 1, 1
        order = [i for i in range(spin_n) if col[i] == -1]

        def _bt(idx):
            if idx == len(order):
                return True
            u = order[idx]
            used = {col[v] for v in adj[u] if col[v] != -1}
            for c in (0, 1, 2):
                if c not in used:
                    col[u] = c
                    if _bt(idx + 1):
                        return True
                    col[u] = -1
            return False

        if _bt(0):
            phi = np.array([c * (2.0 * np.pi / 3.0) for c in col], dtype=np.float64)
        else:
            phi, _ = _solve_classical_coplanar_angles(1.0, 1.0, 1.0, bond_tab, n_spin=spin_n, seed=seed + 7)
    else:
        raise ValueError(f"Unsupported ansatz '{ansatz}' for pinning field")

    h_vec = np.zeros((spin_n, 3), dtype=np.float64)
    h_vec[:, 0] = float(h_mag) * np.sin(phi)
    h_vec[:, 2] = float(h_mag) * np.cos(phi)
    return h_vec, phi


@partial(jax.jit, static_argnames=("spin_n",))
def build_H0_108_jax(
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    J_couplings: jnp.ndarray,
    bond_tab: jnp.ndarray,
    h_vec: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
) -> jnp.ndarray:
    """
    Build the 4*spin_n x 4*spin_n (108x108) BdG matrix H0_108(k) WITHOUT chemical potentials lam,
    including the site-resolved Zeeman field H_h = -sum_m h_m . S_m.
    """
    H0_54 = build_H0_jax(k1, k2, A, B, J_couplings, bond_tab, spin_n=spin_n)
    nk = k1.shape[0]
    n = spin_n
    H0_108 = jnp.zeros((nk, 4 * n, 4 * n), dtype=jnp.complex128)

    B_up = H0_54[:, :n, :n]
    B_dn = H0_54[:, n:, n:]
    A_blk = H0_54[:, :n, n:]
    Ad_blk = H0_54[:, n:, :n]

    # Block 1: {0..n-1, 2n..3n-1}; Block 2: {n..2n-1, 3n..4n-1}
    H0_108 = H0_108.at[:, 0:n, 0:n].set(B_up)
    H0_108 = H0_108.at[:, n : 2 * n, n : 2 * n].set(B_up)
    H0_108 = H0_108.at[:, 2 * n : 3 * n, 2 * n : 3 * n].set(B_dn)
    H0_108 = H0_108.at[:, 3 * n : 4 * n, 3 * n : 4 * n].set(B_dn)

    H0_108 = H0_108.at[:, 0:n, 2 * n : 3 * n].set(A_blk)
    H0_108 = H0_108.at[:, n : 2 * n, 3 * n : 4 * n].set(A_blk)
    H0_108 = H0_108.at[:, 2 * n : 3 * n, 0:n].set(Ad_blk)
    H0_108 = H0_108.at[:, 3 * n : 4 * n, n : 2 * n].set(Ad_blk)

    # Zeeman symmetry-breaking field:
    #   Particle block (0..2n-1): -(1/2) (h . sigma)
    #   Hole block    (2n..4n-1): +(1/2) (h . sigma)
    hx = h_vec[:, 0]
    hy = h_vec[:, 1]
    hz = h_vec[:, 2]
    hm = hx - 1j * hy  # (n,)
    hp = hx + 1j * hy  # (n,)
    idx = jnp.arange(n)

    # Particle block -(1/2) h.sigma
    H0_108 = H0_108.at[:, idx, idx].add(-0.5 * hz[None, :])
    H0_108 = H0_108.at[:, n + idx, n + idx].add(+0.5 * hz[None, :])
    H0_108 = H0_108.at[:, idx, n + idx].add(-0.5 * hm[None, :])
    H0_108 = H0_108.at[:, n + idx, idx].add(-0.5 * hp[None, :])

    # Hole block +(1/2) h.sigma
    H0_108 = H0_108.at[:, 2 * n + idx, 2 * n + idx].add(+0.5 * hz[None, :])
    H0_108 = H0_108.at[:, 3 * n + idx, 3 * n + idx].add(-0.5 * hz[None, :])
    H0_108 = H0_108.at[:, 2 * n + idx, 3 * n + idx].add(+0.5 * hm[None, :])
    H0_108 = H0_108.at[:, 3 * n + idx, 2 * n + idx].add(+0.5 * hp[None, :])
    return H0_108


@partial(jax.jit, static_argnames=("spin_n",))
def add_lambda_diag_108_jax(H0_108: jnp.ndarray, lam: jnp.ndarray, spin_n: int = N_SPIN_CELL) -> jnp.ndarray:
    diag_vals = jnp.concatenate([lam, lam, lam, lam]).astype(jnp.complex128)
    idx = jnp.arange(4 * spin_n)
    return H0_108.at[:, idx, idx].add(diag_vals[None, :])


@partial(jax.jit, static_argnames=("spin_n",))
def Ham_108_jax(
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    bond_tab: jnp.ndarray,
    h_vec: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
) -> jnp.ndarray:
    J_couplings = jnp.array([J1, J2, Jh], dtype=jnp.float64)
    H0 = build_H0_108_jax(k1, k2, A, B, J_couplings, bond_tab, h_vec, spin_n=spin_n)
    return add_lambda_diag_108_jax(H0, lam, spin_n=spin_n)


# =====================================================================
# 2. 108x108 Self-Consistent Sums, Analytic 27x27 Hessian & Manifold-Newton
# =====================================================================

@partial(jax.jit, static_argnames=("spin_n",))
def evaluate_density_and_dual_108_jax(
    H0_108: jnp.ndarray,
    lam: jnp.ndarray,
    target_n: float,
    spin_n: int = N_SPIN_CELL,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Zero-temperature 108x108 Colpa solve, local boson densities n_i, and convex dual objective."""
    n = spin_n
    H = add_lambda_diag_108_jax(H0_108, lam, spin_n=n)
    Ubov, ek = bogoliubov_from_H_batch(H, spin_n=2 * n)

    abs2 = jnp.real(Ubov * jnp.conj(Ubov))  # (nk, 4n, 4n)
    P_diag = jnp.mean(jnp.sum(abs2, axis=2), axis=0)  # (4n,)
    n_i = 0.25 * (
        P_diag[0:n] + P_diag[n : 2 * n] + P_diag[2 * n : 3 * n] + P_diag[3 * n : 4 * n] - 4.0
    )
    # Boson zero-point energy per supercell: (1/4) mean_k sum_nu ek (half of doubled basis)
    f_bos = 0.25 * jnp.mean(jnp.sum(jnp.real(ek), axis=1))
    dual_val = jnp.sum(lam * (target_n + 1.0)) - f_bos
    valid = jnp.all(jnp.isfinite(ek)) & jnp.all(jnp.isfinite(n_i)) & (jnp.min(ek) > 1e-13)
    return dual_val, n_i, Ubov, ek, valid


@partial(jax.jit, static_argnames=("spin_n",))
def compute_lambda_hessian_108_jax(
    Ubov: jnp.ndarray,
    ek: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
) -> jnp.ndarray:
    """Exact analytic 27x27 Hessian H_{mn} = -d<n_m>/d(lam_n) for the 108x108 T=0 BdG state."""
    n = spin_n
    nk = Ubov.shape[0]
    Up = Ubov[:, :, : 2 * n]  # (nk, 4n, 2n)
    Um = Ubov[:, :, 2 * n :]  # (nk, 4n, 2n)
    Ep = jnp.real(ek[:, : 2 * n])
    Em = jnp.real(ek[:, 2 * n :])

    M_pm = (
        jnp.conj(Up[:, 0:n, :, None]) * Um[:, 0:n, None, :]
        + jnp.conj(Up[:, n : 2 * n, :, None]) * Um[:, n : 2 * n, None, :]
        + jnp.conj(Up[:, 2 * n : 3 * n, :, None]) * Um[:, 2 * n : 3 * n, None, :]
        + jnp.conj(Up[:, 3 * n : 4 * n, :, None]) * Um[:, 3 * n : 4 * n, None, :]
    )  # (nk, n, 2n, 2n)
    denom = jnp.maximum(Ep[:, :, None] + Em[:, None, :], 1e-13)
    w_flat = (1.0 / denom).reshape(-1)  # factor 1/2 relative to 54x54 (2.0/denom -> 1.0/denom)
    M_flat = jnp.transpose(M_pm, (1, 0, 2, 3)).reshape(n, -1)
    Hess = (1.0 / nk) * jnp.real((M_flat * w_flat[None, :]) @ jnp.conj(M_flat.T))
    return 0.5 * (Hess + Hess.T)


@partial(jax.jit, static_argnames=("spin_n",))
def saddle_point_sum_108_jax(
    Ubov: jnp.ndarray,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    bond_tab: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Compute (n_i, A_new, B_new, S_vec) from 108x108 Ubov at T = 0.
    S_vec has shape (27, 3) giving <S_m^x>, <S_m^y>, <S_m^z> on every site.
    """
    n = spin_n
    P = jnp.einsum("kac,kbc->kab", Ubov, jnp.conj(Ubov))  # (nk, 4n, 4n)
    P_mean = jnp.mean(P, axis=0)  # (4n, 4n)
    idx = jnp.arange(n)

    # Local boson densities
    n_i = 0.25 * jnp.real(
        P_mean[idx, idx]
        + P_mean[n + idx, n + idx]
        + P_mean[2 * n + idx, 2 * n + idx]
        + P_mean[3 * n + idx, 3 * n + idx]
        - 4.0
    )

    # Local ordered spin vector <S_m> = (1/4) Re Tr_m[(+sigma_p, -sigma_h) P_mean]
    # Check: for Sz: 0.25 * (P_00 - P_11 - P_22 + P_33)
    #        for Sx: 0.25 * (P_01 + P_10 - P_23 - P_32)
    #        for Sy: 0.25 * (i(P_01 - P_10) - i(P_23 - P_32))
    # Wait: verify Sy! S^y = (1/2) (-i b^dag_u b_d + i b^dag_d b_u).
    # Since P_{ab} = <Phi_a Phi_b^dag>, <b^dag_u b_d> = P_{1,0} - 0 = P[n+m, m]!
    # CHECK: <Phi_b^dag Phi_a> = P_{a,b} - delta_{ab} (for particles)!
    # Therefore:
    #   <b^dag_u b_d> = P_{d, u} = P_mean[n+idx, idx]
    #   <b^dag_d b_u> = P_{u, d} = P_mean[idx, n+idx]
    #   <S^x> = 0.5 * Re(<b^dag_u b_d> + <b^dag_d b_u>) = 0.25 * Re(P_{d,u} + P_{u,d} - P_{h2,h1} - P_{h1,h2})
    #   <S^y> = 0.5 * Re(-i <b^dag_u b_d> + i <b^dag_d b_u>) = 0.25 * Re(-i P_{d,u} + i P_{u,d} + i P_{h2,h1} - i P_{h1,h2})
    P_ud = P_mean[idx, n + idx]
    P_du = P_mean[n + idx, idx]
    P_h12 = P_mean[2 * n + idx, 3 * n + idx]
    P_h21 = P_mean[3 * n + idx, 2 * n + idx]

    Sx = 0.25 * jnp.real(P_du + P_ud - P_h21 - P_h12)
    Sy = 0.25 * jnp.real(-1j * P_du + 1j * P_ud + 1j * P_h21 - 1j * P_h12)
    Sz = 0.25 * jnp.real(
        P_mean[idx, idx] - P_mean[n + idx, n + idx] - P_mean[2 * n + idx, 2 * n + idx] + P_mean[3 * n + idx, 3 * n + idx]
    )
    S_vec = jnp.stack([Sx, Sy, Sz], axis=-1)

    # Bond fields: average over Block 1 {0..n-1, 2n..3n-1} and Block 2 {n..2n-1, 3n..4n-1}
    b_i = jnp.asarray(bond_tab[:, 0], dtype=jnp.int32)
    b_j = jnp.asarray(bond_tab[:, 1], dtype=jnp.int32)
    shift_x = bond_tab[:, 2]
    shift_y = bond_tab[:, 3]
    kr = k1[:, None] * shift_x[None, :] + k2[:, None] * shift_y[None, :]
    ep = jnp.exp(1j * kr)
    em = jnp.conj(ep)

    A1 = 0.25 * jnp.mean(em * P[:, b_i, 2 * n + b_j] - ep * P[:, b_j, 2 * n + b_i], axis=0)
    A2 = 0.25 * jnp.mean(em * P[:, n + b_i, 3 * n + b_j] - ep * P[:, n + b_j, 3 * n + b_i], axis=0)
    B1 = 0.25 * jnp.mean(ep * P[:, b_j, b_i] + em * P[:, 2 * n + b_i, 2 * n + b_j], axis=0)
    B2 = 0.25 * jnp.mean(ep * P[:, n + b_j, n + b_i] + em * P[:, 3 * n + b_i, 3 * n + b_j], axis=0)

    A_new = 0.5 * (A1 + A2)
    B_new = 0.5 * (B1 + B2)
    return n_i, A_new, B_new, S_vec


@partial(jax.jit, static_argnames=("spin_n", "max_bisect"))
def retract_mean_n_108_jax(
    H0_108: jnp.ndarray,
    lam_rel: jnp.ndarray,
    target_n: float,
    spin_n: int = N_SPIN_CELL,
    tol: float = 1e-10,
    max_bisect: int = 44,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Device-side 1D bisection retraction onto {lam : mean(n_i(lam)) = target_n} for 108x108 H_BdG."""
    target_n = jnp.asarray(target_n, dtype=jnp.float64)
    tol = jnp.asarray(tol, dtype=jnp.float64)

    H_rel = add_lambda_diag_108_jax(H0_108, lam_rel, spin_n=spin_n)
    min_eig = jnp.min(jax.vmap(lambda M: jnp.min(jnp.linalg.eigvalsh(M)))(H_rel))
    c_floor = -min_eig

    def eval_mean_n(c):
        _, n_i, _, _, valid = evaluate_density_and_dual_108_jax(H0_108, lam_rel + c, target_n, spin_n=spin_n)
        return jnp.mean(n_i), valid

    width0 = jnp.asarray(0.15, dtype=jnp.float64)
    mn_hi0, v_hi0 = eval_mean_n(c_floor + width0)

    def bracket_cond(state):
        width, mn_hi, v_hi, step = state
        return (step < 30) & ((~v_hi) | (mn_hi >= target_n))

    def bracket_body(state):
        width, _, _, step = state
        new_w = width * 2.0
        mn, v = eval_mean_n(c_floor + new_w)
        return (new_w, mn, v, step + jnp.int32(1))

    width_f, _, _, _ = jax.lax.while_loop(bracket_cond, bracket_body, (width0, mn_hi0, v_hi0, jnp.int32(0)))
    lo0, hi0 = c_floor, c_floor + width_f

    def bisect_cond(state):
        lo, hi, c_best, err_best, step = state
        span_tol = 1e-13 * jnp.maximum(1.0, jnp.abs(lo))
        return (step < max_bisect) & (err_best > tol) & ((hi - lo) > span_tol)

    def bisect_body(state):
        lo, hi, c_best, err_best, step = state
        mid = 0.5 * (lo + hi)
        mn, valid = eval_mean_n(mid)
        need_larger = (~valid) | (mn > target_n)
        lo_new = jnp.where(need_larger, mid, lo)
        hi_new = jnp.where(need_larger, hi, mid)
        err_mid = jnp.where(valid, jnp.abs(mn - target_n), jnp.inf)
        better = valid & (err_mid < err_best)
        return (
            lo_new,
            hi_new,
            jnp.where(better, mid, c_best),
            jnp.where(better, err_mid, err_best),
            step + jnp.int32(1),
        )

    init_state = (lo0, hi0, hi0, jnp.asarray(jnp.inf, dtype=jnp.float64), jnp.int32(0))
    _, hi_f, c_best_f, err_best_f, _ = jax.lax.while_loop(bisect_cond, bisect_body, init_state)
    c_star = jnp.where(jnp.isfinite(err_best_f), c_best_f, hi_f)
    lam_star = lam_rel + c_star
    dual_val, n_i, Ubov, ek, _ = evaluate_density_and_dual_108_jax(H0_108, lam_star, target_n, spin_n=spin_n)
    return lam_star, dual_val, n_i, Ubov, ek


def solve_lambda_manifold_108_jax(
    H0_108: jnp.ndarray,
    S: float = 0.5,
    lam_init: Optional[np.ndarray] = None,
    spin_n: int = N_SPIN_CELL,
    tol: float = 1e-9,
    max_newton: int = 12,
) -> Tuple[np.ndarray, jnp.ndarray, jnp.ndarray, float]:
    """27D Manifold-Newton solver for local chemical potentials lam_0..lam_26 in 108x108 H_BdG."""
    target_n = 2.0 * float(S)
    if lam_init is None:
        lam_rel = jnp.zeros((spin_n,), dtype=jnp.float64)
    else:
        la = jnp.asarray(lam_init, dtype=jnp.float64)
        lam_rel = la - jnp.mean(la)

    bisect_tol = min(tol * 0.1, 1e-10)
    lam, dual_val, n_i, Ubov, ek = retract_mean_n_108_jax(H0_108, lam_rel, target_n, spin_n=spin_n, tol=bisect_tol)
    if abs(float(jnp.mean(n_i)) - target_n) > 0.05 * target_n:
        return np.asarray(lam, dtype=np.float64), Ubov, ek, float(jnp.max(jnp.abs(target_n - n_i)))

    val_f = float(dual_val)
    eye_n = jnp.eye(spin_n, dtype=jnp.float64)
    for _ in range(max_newton):
        grad = target_n - n_i
        gmax = float(jnp.max(jnp.abs(grad)))
        if gmax < tol:
            break
        Hess = compute_lambda_hessian_108_jax(Ubov, ek, spin_n=spin_n)
        accepted = False
        val_tol = 1e-7 * max(1.0, abs(val_f))
        for reg in (1e-10, 1e-4):
            dp = -jnp.linalg.solve(Hess + reg * eye_n, grad)
            if float(jnp.dot(dp, grad)) >= 0.0:
                continue
            dp_rel = dp - jnp.mean(dp)
            dp_max = float(jnp.max(jnp.abs(dp_rel)))
            alpha = min(1.0, 0.8 / dp_max) if dp_max > 0.8 else 1.0
            for _ in range(5):
                lam_try, val_try, n_try, U_try, e_try = retract_mean_n_108_jax(
                    H0_108, lam_rel + alpha * dp_rel, target_n, spin_n=spin_n, tol=bisect_tol
                )
                v_try_f = float(val_try)
                g_try = float(jnp.max(jnp.abs(target_n - n_try)))
                if np.isfinite(v_try_f) and (v_try_f <= val_f + val_tol or g_try < 0.9 * gmax):
                    lam_rel = lam_try - jnp.mean(lam_try)
                    lam, dual_val, n_i, Ubov, ek = lam_try, val_try, n_try, U_try, e_try
                    val_f = v_try_f
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break

    gerr = float(jnp.max(jnp.abs(target_n - n_i)))
    return np.asarray(lam, dtype=np.float64), Ubov, ek, gerr


def optimize_saddle_point_108(
    k1: np.ndarray,
    k2: np.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    S: float,
    bond_tab: np.ndarray,
    ansatz: str = "order13",
    h_mag: Optional[float] = None,
    h_vec: Optional[np.ndarray] = None,
    A_init: Optional[np.ndarray] = None,
    B_init: Optional[np.ndarray] = None,
    lam_init: Optional[np.ndarray] = None,
    mixing: float = 0.45,
    anderson_m: int = 5,
    tol: float = 1e-7,
    max_iter: int = 150,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Solve the 108x108 symmetry-breaking saddle point at finite pinning field h_mag
    (default h_mag = 1 / N_sites = 1 / (27 * nc), following Pomponio et al. PRB 2024).
    """
    bond_tab_num = convert_bond_table_to_jax_array(bond_tab)
    k1_j = jnp.asarray(k1, dtype=jnp.float64)
    k2_j = jnp.asarray(k2, dtype=jnp.float64)
    bt_j = jnp.asarray(bond_tab_num, dtype=jnp.float64)
    J_couplings = jnp.array([J1, J2, Jh], dtype=jnp.float64)
    nc = int(k1_j.shape[0])
    spin_n = N_SPIN_CELL

    if h_vec is None:
        h_use = (1.0 / (spin_n * nc)) if h_mag is None else float(h_mag)
        h_vec_np, phi_ref = build_pinning_field(ansatz, J1, J2, Jh, bond_tab_num, h_mag=h_use, spin_n=spin_n)
    else:
        h_vec_np = np.asarray(h_vec, dtype=np.float64)
        h_use = float(np.max(np.linalg.norm(h_vec_np, axis=1)))
        phi_ref = np.arctan2(h_vec_np[:, 0], h_vec_np[:, 2])
    h_vec_j = jnp.asarray(h_vec_np, dtype=jnp.float64)

    if A_init is None or B_init is None:
        A, B = build_initial_ansatz(ansatz, J1, J2, Jh, S, bond_tab_num, spin_n=spin_n)
    else:
        A = np.asarray(A_init, dtype=np.complex128).copy()
        B = np.asarray(B_init, dtype=np.complex128).copy()
    lam = None if lam_init is None else np.asarray(lam_init, dtype=np.float64).copy()

    diis = _AndersonAccelerator(m=anderson_m, beta_mix=mixing)
    b_type = bond_tab_num[:, 6].astype(int)
    J_arr = np.array([J1, J2, Jh], dtype=np.float64)[b_type]

    converged = False
    err = float("inf")
    gerr = float("inf")
    Ubov = None
    ek = None
    S_vec = np.zeros((spin_n, 3), dtype=np.float64)

    if verbose:
        print(f"\n--- 108x108 Symmetry-Breaking Saddle Point (ansatz={ansatz}, J2={J2:g}, h={h_use:.3e}, Ns={spin_n*nc}) ---")

    for step in range(1, max_iter + 1):
        H0_108 = build_H0_108_jax(k1_j, k2_j, jnp.asarray(A), jnp.asarray(B), J_couplings, bt_j, h_vec_j, spin_n=spin_n)
        inner_tol = min(1e-6, max(err * 1e-3, min(tol * 0.01, 1e-10))) if step > 1 else 1e-7
        lam, Ubov, ek, gerr = solve_lambda_manifold_108_jax(H0_108, S=S, lam_init=lam, spin_n=spin_n, tol=inner_tol)
        if gerr > 1e-3:
            lam, Ubov, ek, gerr = solve_lambda_manifold_108_jax(H0_108, S=S, lam_init=None, spin_n=spin_n, tol=inner_tol)

        _, A_new_j, B_new_j, S_vec_j = saddle_point_sum_108_jax(Ubov, k1_j, k2_j, bt_j, spin_n=spin_n)
        A_new = np.asarray(A_new_j, dtype=np.complex128)
        B_new = np.asarray(B_new_j, dtype=np.complex128)
        S_vec = np.asarray(S_vec_j, dtype=np.float64)

        err = float(max(np.max(np.abs(A_new - A)), np.max(np.abs(B_new - B))))
        e_site = float(np.sum(J_arr * (np.abs(B) ** 2 - np.abs(A) ** 2)) / spin_n)
        m_ord = float(np.mean(np.linalg.norm(S_vec, axis=1)))
        gap_min = float(jnp.min(ek))

        if verbose and (step == 1 or step % 5 == 0 or err < tol):
            print(
                f"  [Iter {step:3d}] err={err:.2e}  gerr={gerr:.2e}  E/N={e_site:.6f}  "
                f"gap={gap_min:.5f}  |m|={m_ord:.4f}",
                flush=True,
            )

        if err < tol and gerr < 1e-7:
            A, B = A_new, B_new
            converged = True
            H0_f = build_H0_108_jax(k1_j, k2_j, jnp.asarray(A), jnp.asarray(B), J_couplings, bt_j, h_vec_j, spin_n=spin_n)
            lam, Ubov, ek, gerr = solve_lambda_manifold_108_jax(H0_f, S=S, lam_init=lam, spin_n=spin_n, tol=1e-11)
            _, _, _, S_vec_j = saddle_point_sum_108_jax(Ubov, k1_j, k2_j, bt_j, spin_n=spin_n)
            S_vec = np.asarray(S_vec_j, dtype=np.float64)
            break

        if step <= 3 or anderson_m <= 0:
            A = (1.0 - mixing) * A + mixing * A_new
            B = (1.0 - mixing) * B + mixing * B_new
        else:
            nb = bond_tab_num.shape[0]
            x_vec = np.concatenate([A.real, A.imag, B.real, B.imag])
            g_vec = np.concatenate([A_new.real, A_new.imag, B_new.real, B_new.imag])
            x_next = diis.step(x_vec, g_vec)
            A_c = x_next[0:nb] + 1j * x_next[nb : 2 * nb]
            B_c = x_next[2 * nb : 3 * nb] + 1j * x_next[3 * nb : 4 * nb]
            if np.max(np.abs(A_c)) > S + 1.5 or np.max(np.abs(B_c)) > S + 1.0:
                diis.reset()
                A = (1.0 - mixing) * A + mixing * A_new
                B = (1.0 - mixing) * B + mixing * B_new
            else:
                A, B = A_c, B_c

    ek_np = np.asarray(ek, dtype=np.float64)
    e_sorted = np.sort(ek_np[:, : 2 * spin_n], axis=1)
    k_min_idx = int(np.argmin(e_sorted[:, 0]))
    gap_plus = float(e_sorted[k_min_idx, 0])
    gap_minus = float(e_sorted[k_min_idx, 1])

    return {
        "A": A,
        "B": B,
        "lam": lam,
        "h_vec": h_vec_np,
        "h_mag": h_use,
        "phi_ref": phi_ref,
        "S_vec": S_vec,
        "ordered_moment": float(np.mean(np.linalg.norm(S_vec, axis=1))),
        "Ubov": Ubov,
        "ek": ek,
        "energy_per_site": float(np.sum(J_arr * (np.abs(B) ** 2 - np.abs(A) ** 2)) / spin_n),
        "spinon_gap_plus": gap_plus,
        "spinon_gap_minus": gap_minus,
        "field_err": err,
        "density_err": gerr,
        "converged": converged,
        "n_iter": step,
        "ansatz": ansatz,
    }


# =====================================================================
# 3. 108x108 Full 243-Field 1/N Gaussian RPA (All 3 Polarizations + Charge)
# =====================================================================

def _project_spin_and_charge_108(
    U_left: jnp.ndarray,
    U_right: jnp.ndarray,
    phase_m: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Project V^x(q), V^y(q), V^z(q), and V^{ch}(q) between (U_left, U_right)
    in the 108-component basis Phi = (b_up, b_dn, b^dag_dn, -b^dag_up)^T.
      V^alpha = 0.5 * diag( +sigma^alpha kron F, -sigma^alpha kron F )
      V^{ch}  = diag( +I_2 kron F, +I_2 kron F )
    Returns (M_x, M_y, M_z, M_ch), each of shape (nc, N_a, N_b).
    """
    n = spin_n
    UL0 = jnp.conj(U_left[:, 0:n, :])
    UL1 = jnp.conj(U_left[:, n : 2 * n, :])
    UL2 = jnp.conj(U_left[:, 2 * n : 3 * n, :])
    UL3 = jnp.conj(U_left[:, 3 * n : 4 * n, :])

    UR0 = U_right[:, 0:n, :]
    UR1 = U_right[:, n : 2 * n, :]
    UR2 = U_right[:, 2 * n : 3 * n, :]
    UR3 = U_right[:, 3 * n : 4 * n, :]

    def _dot(A, B):
        return jnp.einsum("kma,m,kmb->kab", A, phase_m, B)

    d00, d11, d22, d33 = _dot(UL0, UR0), _dot(UL1, UR1), _dot(UL2, UR2), _dot(UL3, UR3)
    d01, d10, d23, d32 = _dot(UL0, UR1), _dot(UL1, UR0), _dot(UL2, UR3), _dot(UL3, UR2)

    M_x = 0.5 * (d01 + d10 - d23 - d32)
    M_y = 0.5 * (-1j * d01 + 1j * d10 + 1j * d23 - 1j * d32)
    M_z = 0.5 * (d00 - d11 - d22 + d33)
    M_ch = d00 + d11 + d22 + d33
    return M_x, M_y, M_z, M_ch


def _project_internal_243_108(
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
    spin_n: int = N_SPIN_CELL,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Project all 243 spin-singlet internal vertices onto 108x108 Bogoliubov states
    by summing Block 1 ({0..n-1, 2n..3n-1}) and Block 2 ({n..2n-1, 3n..4n-1}).
    """
    n = spin_n
    UL_b1 = jnp.concatenate([U_left[:, 0:n, :], U_left[:, 2 * n : 3 * n, :]], axis=1)
    UR_b1 = jnp.concatenate([U_right[:, 0:n, :], U_right[:, 2 * n : 3 * n, :]], axis=1)
    UL_b2 = jnp.concatenate([U_left[:, n : 2 * n, :], U_left[:, 3 * n : 4 * n, :]], axis=1)
    UR_b2 = jnp.concatenate([U_right[:, n : 2 * n, :], U_right[:, 3 * n : 4 * n, :]], axis=1)

    MR1, ML1 = _project_sparse_internal_vertices(
        UL_b1, UR_b1, k1_left, k2_left, k1_right, k2_right, J_bond, b_i, b_j, shift_x, shift_y, n
    )
    MR2, ML2 = _project_sparse_internal_vertices(
        UL_b2, UR_b2, k1_left, k2_left, k1_right, k2_right, J_bond, b_i, b_j, shift_x, shift_y, n
    )
    return MR1 + MR2, ML1 + ML2


@partial(jax.jit, static_argnames=("spin_n",))
def _compute_gaussian_108_for_q(
    q_cell: jnp.ndarray,
    q_cart: jnp.ndarray,
    omega_array: jnp.ndarray,
    eta: float,
    A: jnp.ndarray,
    B: jnp.ndarray,
    lam: jnp.ndarray,
    h_vec: jnp.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: jnp.ndarray,
    k2_all: jnp.ndarray,
    bond_tab_jax: jnp.ndarray,
    spin_positions: jnp.ndarray,
    U_k: jnp.ndarray,
    eng_k: jnp.ndarray,
    spin_n: int = N_SPIN_CELL,
    gauge_reg: float = 1e-8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute SP and 243-field 1/N RPA susceptibilities for ALL 4 channels (xx, yy, zz, ch)
    simultaneously at a single momentum q across omega_array, using VRAM-safe jax.lax.scan.

    Returns (chi_sp, chi_fl), each of shape (n_omega, 4) for channels [xx, yy, zz, charge].
    """
    n = spin_n
    nc = k1_all.shape[0]
    kp1 = k1_all + q_cell[0]
    kp2 = k2_all + q_cell[1]

    H_kp = Ham_108_jax(kp1, kp2, A, B, lam, J1, J2, Jh, bond_tab_jax, h_vec, spin_n=n)
    U_kp, eng_kp = bogoliubov_from_H_batch(H_kp, spin_n=2 * n)

    b_i = jnp.asarray(bond_tab_jax[:, 0], dtype=jnp.int32)
    b_j = jnp.asarray(bond_tab_jax[:, 1], dtype=jnp.int32)
    shift_x = bond_tab_jax[:, 2]
    shift_y = bond_tab_jax[:, 3]
    b_type = jnp.asarray(bond_tab_jax[:, 6], dtype=jnp.int32)
    J_bond = jnp.array([J1, J2, Jh], dtype=jnp.float64)[b_type]

    pi0_diag = jnp.concatenate([J_bond, J_bond, -J_bond, -J_bond, jnp.zeros((n,), dtype=jnp.float64)])
    n_fields = pi0_diag.shape[0]
    Pi0_reg = jnp.diag(pi0_diag).astype(jnp.complex128) + gauge_reg * jnp.eye(n_fields, dtype=jnp.complex128)

    phase_m = jnp.exp(1j * (spin_positions @ q_cart))

    Ep_kp, Em_kp = jnp.real(eng_kp[:, : 2 * n]), jnp.real(eng_kp[:, 2 * n :])
    Ep_k, Em_k = jnp.real(eng_k[:, : 2 * n]), jnp.real(eng_k[:, 2 * n :])

    # Channel 1: a in -, b in + (pref = -0.5 / nc, dE = -(Em_kp + Ep_k))
    U_kp_m, U_k_p = U_kp[:, :, 2 * n :], U_k[:, :, : 2 * n]
    Mx1, My1, Mz1, Mch1 = _project_spin_and_charge_108(U_kp_m, U_k_p, phase_m, n)
    M_ext_1 = jnp.stack([Mx1, My1, Mz1, Mch1], axis=-1).reshape(-1, 4)
    MR1, ML1 = _project_internal_243_108(
        U_kp_m, U_k_p, kp1, kp2, k1_all, k2_all, J_bond, b_i, b_j, shift_x, shift_y, n
    )
    MR1, ML1 = MR1.reshape(-1, n_fields), ML1.reshape(-1, n_fields)
    dE_1 = (-Em_kp[:, :, None] - Ep_k[:, None, :]).reshape(-1)

    # Channel 2: a in +, b in - (pref = +0.5 / nc, dE = +(Ep_kp + Em_k))
    U_kp_p, U_k_m = U_kp[:, :, : 2 * n], U_k[:, :, 2 * n :]
    Mx2, My2, Mz2, Mch2 = _project_spin_and_charge_108(U_kp_p, U_k_m, phase_m, n)
    M_ext_2 = jnp.stack([Mx2, My2, Mz2, Mch2], axis=-1).reshape(-1, 4)
    MR2, ML2 = _project_internal_243_108(
        U_kp_p, U_k_m, kp1, kp2, k1_all, k2_all, J_bond, b_i, b_j, shift_x, shift_y, n
    )
    MR2, ML2 = MR2.reshape(-1, n_fields), ML2.reshape(-1, n_fields)
    dE_2 = (+Ep_kp[:, :, None] + Em_k[:, None, :]).reshape(-1)

    M_ext = jnp.concatenate([M_ext_1, M_ext_2], axis=0)      # (P, 4)
    M_ext_c = jnp.conj(M_ext)
    M_R = jnp.concatenate([MR1, MR2], axis=0)                # (P, 243)
    M_L = jnp.concatenate([ML1, ML2], axis=0)                # (P, 243)
    dE = jnp.concatenate([dE_1, dE_2], axis=0)               # (P,)
    pref = jnp.concatenate([
        jnp.full(dE_1.shape, -0.5 / nc, dtype=jnp.float64),
        jnp.full(dE_2.shape, +0.5 / nc, dtype=jnp.float64),
    ])

    def _scan_omega(_, w):
        c_p = pref / (w + 1j * eta + dE)  # (P,)
        # SP: (4,)
        chi_sp_w = jnp.sum(c_p[:, None] * M_ext * M_ext_c, axis=0) / n
        # Mixed vertices: (4, 243)
        Lam_L_w = (M_ext.T * c_p[None, :]) @ M_L
        Lam_R_w = (M_ext_c.T * c_p[None, :]) @ M_R
        # 243x243 fluctuation kernel
        Pi_w = (M_L.T * c_p[None, :]) @ M_R
        S2_w = Pi0_reg - Pi_w
        # Solve S2_w @ X = Lam_L_w.T for all 4 channels at once -> X: (243, 4)
        X_w = jnp.linalg.solve(S2_w, Lam_L_w.T)
        chi_fl_w = jnp.sum(Lam_R_w * X_w.T, axis=1) / n
        return None, (chi_sp_w, chi_fl_w)

    _, (chi_sp_all, chi_fl_all) = jax.lax.scan(_scan_omega, None, omega_array)
    return chi_sp_all, chi_fl_all


def calculate_spectral_108_rpa(
    q_cell_path: np.ndarray,
    q_cart_path: np.ndarray,
    omega_array: np.ndarray,
    eta: float,
    A: np.ndarray,
    B: np.ndarray,
    lam: np.ndarray,
    h_vec: np.ndarray,
    J1: float,
    J2: float,
    Jh: float,
    k1_all: np.ndarray,
    k2_all: np.ndarray,
    bond_tab: np.ndarray,
    spin_positions: np.ndarray,
    spin_n: int = N_SPIN_CELL,
    gauge_reg: float = 1e-8,
) -> Dict[str, np.ndarray]:
    """
    Compute SP and full 243-field 1/N Gaussian RPA dynamical spin structure factors
    along a momentum path in the 108x108 doubled-Nambu basis.

    Returns dict with shapes (n_omega, n_q):
      - S_sp_xx, S_sp_yy, S_sp_zz, S_sp_tot
      - S_rpa_xx, S_rpa_yy, S_rpa_zz, S_rpa_tot
      - charge_rel_err (max relative charge cancellation residual across path & omega)
    """
    bt_j = jnp.asarray(convert_bond_table_to_jax_array(bond_tab), dtype=jnp.float64)
    A_j = jnp.asarray(A, dtype=jnp.complex128)
    B_j = jnp.asarray(B, dtype=jnp.complex128)
    lam_j = jnp.asarray(lam, dtype=jnp.float64)
    h_j = jnp.asarray(h_vec, dtype=jnp.float64)
    k1_j = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_j = jnp.asarray(k2_all, dtype=jnp.float64)
    pos_j = jnp.asarray(spin_positions, dtype=jnp.float64)
    om_j = jnp.asarray(omega_array, dtype=jnp.float64)

    H_k = Ham_108_jax(k1_j, k2_j, A_j, B_j, lam_j, float(J1), float(J2), float(Jh), bt_j, h_j, spin_n=spin_n)
    U_k, eng_k = bogoliubov_from_H_batch(H_k, spin_n=2 * spin_n)

    nq = q_cell_path.shape[0]
    nw = omega_array.shape[0]
    chi_sp_out = np.zeros((nq, nw, 4), dtype=np.complex128)
    chi_fl_out = np.zeros((nq, nw, 4), dtype=np.complex128)

    for iq in range(nq):
        qc = jnp.asarray(q_cell_path[iq], dtype=jnp.float64)
        qx = jnp.asarray(q_cart_path[iq], dtype=jnp.float64)
        csp, cfl = _compute_gaussian_108_for_q(
            qc, qx, om_j, float(eta), A_j, B_j, lam_j, h_j,
            float(J1), float(J2), float(Jh), k1_j, k2_j, bt_j, pos_j, U_k, eng_k,
            spin_n=spin_n, gauge_reg=gauge_reg,
        )
        chi_sp_out[iq] = np.asarray(csp)
        chi_fl_out[iq] = np.asarray(cfl)

    S_sp = (np.imag(chi_sp_out) / np.pi).transpose(1, 0, 2)             # (nw, nq, 4)
    S_rpa = (np.imag(chi_sp_out + chi_fl_out) / np.pi).transpose(1, 0, 2)

    ch_sp = chi_sp_out[:, :, 3]
    ch_tot = chi_sp_out[:, :, 3] + chi_fl_out[:, :, 3]
    ch_rel = float(np.max(np.abs(ch_tot)) / max(float(np.max(np.abs(ch_sp))), 1e-15))

    return {
        "S_sp_xx": S_sp[:, :, 0],
        "S_sp_yy": S_sp[:, :, 1],
        "S_sp_zz": S_sp[:, :, 2],
        "S_sp_tot": S_sp[:, :, 0] + S_sp[:, :, 1] + S_sp[:, :, 2],
        "S_rpa_xx": S_rpa[:, :, 0],
        "S_rpa_yy": S_rpa[:, :, 1],
        "S_rpa_zz": S_rpa[:, :, 2],
        "S_rpa_tot": S_rpa[:, :, 0] + S_rpa[:, :, 1] + S_rpa[:, :, 2],
        "charge_rel_err": ch_rel,
    }
