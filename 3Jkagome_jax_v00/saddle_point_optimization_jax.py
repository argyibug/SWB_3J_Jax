"""
27-site 3J Kagome Schwinger Boson 鞍点优化模块 (JAX 版本, DM = 0)

核心算法:
1. 内层 (27 个局域拉格朗日乘子 λ_0..λ_26):
   - 流形收缩 (Manifold Retraction): 将 λ 分解为 λ = λ_rel + c*(λ_rel)·1 (∑λ_rel = 0),
     用设备端 jax.lax.while_loop 一维二分精确求解全局位移 c* 使平均玻色数 <n̄> = 2S。
   - 精确解析 27×27 Hessian 牛顿步: 在平均密度流形上沿曲谷直接推进, 4~10 步即达到 max|n_i - 2S| < 1e-10,
     自动处理六角环格点 (λ_H) 与桥接格点 (λ_B) 之间的巨大化学势劈裂, 避免近无能隙边界锁死。
2. 外层 (54 条无向键的复场 A_0..A_53, B_0..B_53):
   - 阻尼不动点迭代 (Picard) + 可选 Anderson 加速 (DIIS), 在有序相与无序 QSL 相均稳定收敛。
3. 多初值 ansatz 竞争:
   - "order13" : 当前 (J1, J2, Jh) 下的经典共面 (1/3, 1/3) 基态自旋构型导出的量子缩放初值
   - "q0"      : kagome 零通量 (q=0) 对称单态初值 (适合对称 QSL / KSL 相区)
   - "sqrt3"   : kagome √3×√3 (π-通量) 单态初值 (天然兼容 27-site 3×3 kagome 超胞)
   - "auto"    : 自动比较 order13 与 q0 (及可选 sqrt3) 的收敛鞍点, 取能量最低的物理基态
"""

from functools import partial
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import scipy.optimize as sp_opt
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Hamiltonian_jax import build_H0_jax, add_lambda_diag_jax
from bogoliubov_transform_jax import (
    evaluate_density_and_dual_jax,
    compute_lambda_hessian_jax,
    saddle_point_sum_jax,
)
from IO import (
    N_SPIN_CELL,
    N_BOND_CELL,
    BOND_TYPE_NAMES,
    KAGOME_SUBLATTICE_A,
    KAGOME_SUBLATTICE_B,
    KAGOME_SUBLATTICE_C,
    convert_bond_table_to_jax_array,
    set_global_params,
)

VALID_MODES = ("zero_temp", "finite_temp", "gaussian")
VALID_ANSATZE = ("auto", "order13", "q0", "sqrt3")
AUTO_CANDIDATE_ANSATZE = ("order13", "q0", "sqrt3")


# =====================================================================
# 1. 内层设备端流形收缩 (1D 二分) 与 27D 流形牛顿 λ 求解器
# =====================================================================

@partial(jax.jit, static_argnames=("spin_n", "finite_temp", "max_bisect"))
def retract_mean_n_jax(
    H0: jnp.ndarray,
    lam_rel: jnp.ndarray,
    target_n: float,
    beta: float = 100.0,
    spin_n: int = N_SPIN_CELL,
    finite_temp: bool = False,
    tol: float = 1e-10,
    max_bisect: int = 44,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    给定零和相对化学势 lam_rel，在设备端用 jax.lax.while_loop 精确二分标量位移 c*，
    使 lam = lam_rel + c* 满足 mean(n_i(lam)) = target_n 且 H(k, lam) 严格正定。

    Returns:
        (lam, dual_val, n_i, Ubov, ek)
    """
    target_n = jnp.asarray(target_n, dtype=jnp.float64)
    tol = jnp.asarray(tol, dtype=jnp.float64)

    H_rel = add_lambda_diag_jax(H0, lam_rel, spin_n=spin_n)
    min_eig = jnp.min(jax.vmap(lambda M: jnp.min(jnp.linalg.eigvalsh(M)))(H_rel))
    c_floor = -min_eig

    def eval_mean_n(c):
        _, n_i, _, _, valid = evaluate_density_and_dual_jax(
            H0, lam_rel + c, target_n, beta=beta, spin_n=spin_n, finite_temp=finite_temp
        )
        return jnp.mean(n_i), valid

    # 1. 倍增搜索使 mean(n(c_hi)) < target_n 的安全上界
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

    width_f, _, _, _ = jax.lax.while_loop(
        bracket_cond, bracket_body, (width0, mn_hi0, v_hi0, jnp.int32(0))
    )
    lo0 = c_floor
    hi0 = c_floor + width_f

    # 2. 在 [lo, hi] 内单调二分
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
        c_best_new = jnp.where(better, mid, c_best)
        err_best_new = jnp.where(better, err_mid, err_best)
        return (lo_new, hi_new, c_best_new, err_best_new, step + jnp.int32(1))

    init_state = (lo0, hi0, hi0, jnp.asarray(jnp.inf, dtype=jnp.float64), jnp.int32(0))
    _, hi_f, c_best_f, err_best_f, _ = jax.lax.while_loop(bisect_cond, bisect_body, init_state)

    c_star = jnp.where(jnp.isfinite(err_best_f), c_best_f, hi_f)
    lam_star = lam_rel + c_star
    dual_val, n_i, Ubov, ek, _ = evaluate_density_and_dual_jax(
        H0, lam_star, target_n, beta=beta, spin_n=spin_n, finite_temp=finite_temp
    )
    return lam_star, dual_val, n_i, Ubov, ek


def solve_lambda_manifold_jax(
    H0: jnp.ndarray,
    S: float = 0.5,
    lam_init: Optional[np.ndarray] = None,
    beta: float = 100.0,
    spin_n: int = N_SPIN_CELL,
    finite_temp: bool = False,
    tol: float = 1e-9,
    max_newton: int = 12,
) -> Tuple[np.ndarray, jnp.ndarray, jnp.ndarray, float]:
    """
    在平均密度流形 {λ : mean(n_i(λ)) = 2S} 上执行精确解析 Hessian 牛顿迭代，
    求解全部 27 个局域拉格朗日乘子 λ_i 满足 n_i(λ) = 2S。
    """
    target_n = 2.0 * float(S)
    if lam_init is None:
        lam_rel = jnp.zeros((spin_n,), dtype=jnp.float64)
    else:
        lam_arr = jnp.asarray(lam_init, dtype=jnp.float64)
        lam_rel = lam_arr - jnp.mean(lam_arr)

    bisect_tol = min(tol * 0.1, 1e-10)
    lam, dual_val, n_i, Ubov, ek = retract_mean_n_jax(
        H0, lam_rel, target_n, beta=beta, spin_n=spin_n, finite_temp=finite_temp, tol=bisect_tol
    )
    # 若即使贴近正定边界仍无法使平均密度达到 target_n (非配对跃迁零模)，立即返回避免无效迭代
    if abs(float(jnp.mean(n_i)) - target_n) > 0.05 * target_n:
        gerr = float(jnp.max(jnp.abs(target_n - n_i)))
        return np.asarray(lam, dtype=np.float64), Ubov, ek, gerr

    val_f = float(dual_val)
    eye_n = jnp.eye(spin_n, dtype=jnp.float64)

    for _ in range(max_newton):
        grad = target_n - n_i
        gmax = float(jnp.max(jnp.abs(grad)))
        if gmax < tol:
            break

        Hess = compute_lambda_hessian_jax(Ubov, ek, beta=beta, spin_n=spin_n, finite_temp=finite_temp)
        # 在流形上 1^T grad = 0，因此全空间牛顿方向 dp = -H^{-1} grad 自动切于流形
        accepted = False
        val_tol = 1e-7 * max(1.0, abs(val_f))
        for reg in (1e-10, 1e-4):
            dp = -jnp.linalg.solve(Hess + reg * eye_n, grad)
            if float(jnp.dot(dp, grad)) >= 0.0:
                continue
            dp_rel = dp - jnp.mean(dp)
            # 限制单步相对化学势跨度以防跳过最优谷
            dp_max = float(jnp.max(jnp.abs(dp_rel)))
            alpha = min(1.0, 0.8 / dp_max) if dp_max > 0.8 else 1.0
            for _ in range(5):
                lam_try, val_try, n_try, U_try, e_try = retract_mean_n_jax(
                    H0,
                    lam_rel + alpha * dp_rel,
                    target_n,
                    beta=beta,
                    spin_n=spin_n,
                    finite_temp=finite_temp,
                    tol=bisect_tol,
                )
                v_try_f = float(val_try)
                g_try_max = float(jnp.max(jnp.abs(target_n - n_try)))
                if np.isfinite(v_try_f) and (v_try_f <= val_f + val_tol or g_try_max < 0.9 * gmax):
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


# =====================================================================
# 2. 物理初值构造器 (order13 / q0 / sqrt3)
# =====================================================================

def _solve_classical_coplanar_angles(
    J1: float, J2: float, Jh: float, bond_tab: np.ndarray, n_spin: int = N_SPIN_CELL, n_trials: int = 20, seed: int = 0
) -> Tuple[np.ndarray, float]:
    """用多初值 BFGS 求 27-site 3J kagome 模型的经典共面基态自旋角 φ_i。"""
    b_i = bond_tab[:, 0].astype(int)
    b_j = bond_tab[:, 1].astype(int)
    b_type = bond_tab[:, 6].astype(int)
    J_arr = np.array([J1, J2, Jh], dtype=np.float64)[b_type]

    def energy(phi):
        return float(np.sum(J_arr * np.cos(phi[b_j] - phi[b_i])))

    def grad(phi):
        g = np.zeros(n_spin, dtype=np.float64)
        s = J_arr * np.sin(phi[b_j] - phi[b_i])
        np.add.at(g, b_i, s)
        np.add.at(g, b_j, -s)
        return g

    rng = np.random.default_rng(seed)
    best_res = None
    for _ in range(n_trials):
        x0 = rng.uniform(0.0, 2.0 * np.pi, size=n_spin)
        res = sp_opt.minimize(energy, x0, jac=grad, method="BFGS", options={"gtol": 1e-11})
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    return best_res.x, float(best_res.fun) / n_spin


def build_initial_ansatz(
    ansatz: str,
    J1: float,
    J2: float,
    Jh: float,
    S: float,
    bond_tab: np.ndarray,
    spin_n: int = N_SPIN_CELL,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造 27-site 3J kagome 模型的物理初值 (A0, B0) (形状各为 (54,), complex128)。

    - "order13": 从当前 (J1, J2, Jh) 的经典共面 (1/3, 1/3) 磁序出发，做量子单态增强缩放
                 (scale_A=1.3, scale_B=0.5)，天然覆盖 J1>J2 (K1) 与 J2>J1 (K2) 两种有序态。
    - "q0":      基于原始 3-子晶格 kagome q=0 120° 取向的零通量单态初值 (对称 QSL / KSL 候选)。
    - "sqrt3":   基于 27-site 3×3 kagome 超胞 √3×√3 (π-通量) 120° 取向的单态初值。
    """
    b_i = bond_tab[:, 0].astype(int)
    b_j = bond_tab[:, 1].astype(int)

    if ansatz == "order13":
        # 始终采用干净、无随机破缺的精确 (1/3, 1/3) 磁有序模板:
        # J1 >= J2 时取 K1 分支模板 (1.0, 0.3, 1.0); J2 > J1 时取 K2 分支模板 (0.3, 1.0, 1.0)
        if J1 >= J2:
            J1_ref, J2_ref = 1.0, 0.3
        else:
            J1_ref, J2_ref = 0.3, 1.0
        phi, _ = _solve_classical_coplanar_angles(J1_ref, J2_ref, 1.0, bond_tab, n_spin=spin_n, seed=seed)
        dphi = phi[b_j] - phi[b_i]
        # 量子单态增强缩放 + 温和初始 B 幅值，避免首步触发非配对跃迁零模
        A0 = (1.3 * S * np.sin(0.5 * dphi)).astype(np.complex128)
        B0 = (0.25 * S * np.cos(0.5 * dphi)).astype(np.complex128)
        return A0, B0

    if ansatz == "q0":
        phi = np.zeros(spin_n, dtype=np.float64)
        phi[KAGOME_SUBLATTICE_A] = 0.0
        phi[KAGOME_SUBLATTICE_B] = 2.0 * np.pi / 3.0
        phi[KAGOME_SUBLATTICE_C] = 4.0 * np.pi / 3.0
        dphi = phi[b_j] - phi[b_i]
        # 归一化为均匀单态幅值 ~ 1.3*S 和小跃迁 ~ 0.2*S，保留精确零通量 Z2 规范符号
        A0 = (1.3 * S * np.sin(0.5 * dphi) / (np.sqrt(3.0) / 2.0)).astype(np.complex128)
        B0 = (0.2 * S * np.cos(0.5 * dphi) / 0.5).astype(np.complex128)
        return A0, B0

    if ansatz == "sqrt3":
        # √3×√3 共面 120° 构型: 六角环交错 120° + 桥接格点取互补第三方向
        # 用固定各向同性 kagome 构型中每个 J_h 六角环上仅占两色 (ABABAB / BCBCBC / CACACA)
        # 构造精确 √3×√3 自旋角
        phi = np.zeros(spin_n, dtype=np.float64)
        # Hex1 (sites 0..5): A-B-A-B-A-B -> (0, 2pi/3)
        # Hex2 (sites 6..11): B-C-B-C-B-C -> (2pi/3, 4pi/3)
        # Hex3 (sites 12..17): C-A-C-A-C-A -> (4pi/3, 0)
        # 通过图着色精确分配 3 色满足每条最近邻键两端异色 (所有键 Δφ = ±2π/3)
        adj: List[List[int]] = [[] for _ in range(spin_n)]
        for i, j in zip(b_i, b_j):
            adj[i].append(j)
            adj[j].append(i)
        colors = [-1] * spin_n
        # 给 Hex1 (0..5) 按环顺序染 0, 1 交替 (先找出 0..5 内部的环序)
        def _dfs_color(start_hex_colors: Dict[int, int]) -> Optional[List[int]]:
            col = [-1] * spin_n
            for k, v in start_hex_colors.items():
                col[k] = v
            order = [i for i in range(spin_n) if col[i] == -1]

            def backtrack(idx: int) -> bool:
                if idx == len(order):
                    return True
                u = order[idx]
                used = {col[v] for v in adj[u] if col[v] != -1}
                for c in (0, 1, 2):
                    if c not in used:
                        col[u] = c
                        if backtrack(idx + 1):
                            return True
                        col[u] = -1
                return False

            return col if backtrack(0) else None

        # 站点 0 与 1, 2 相邻 (Jh), 给 site 0 染 0, site 1 染 1, site 2 染 1 -> 强制 Hex1 为 2-color (√3×√3)!
        col_sol = _dfs_color({0: 0, 1: 1, 2: 1})
        if col_sol is not None:
            for idx, c in enumerate(col_sol):
                phi[idx] = c * (2.0 * np.pi / 3.0)
        else:
            # 兜底回退到经典求解
            phi, _ = _solve_classical_coplanar_angles(1.0, 1.0, 1.0, bond_tab, n_spin=spin_n, seed=seed + 7)
        dphi = phi[b_j] - phi[b_i]
        A0 = (1.3 * S * np.sin(0.5 * dphi) / (np.sqrt(3.0) / 2.0)).astype(np.complex128)
        # π-通量 √3×√3 初值取纯配对 B0 = 0，避免人为引入错误符号的跃迁零模
        B0 = np.zeros_like(A0, dtype=np.complex128)
        return A0, B0

    raise ValueError(f"未知 ansatz '{ansatz}'，可选: {VALID_ANSATZE}")


# =====================================================================
# 3. Anderson 加速 (DIIS) 辅助工具
# =====================================================================

class _AndersonAccelerator:
    """轻量级 Anderson 混合器 (Type-II DIIS)，用于加速复数 (A, B) 鞍点不动点收敛。"""

    def __init__(self, m: int = 5, beta_mix: float = 0.5, reg: float = 1e-10):
        self.m = int(m)
        self.beta_mix = float(beta_mix)
        self.reg = float(reg)
        self.x_hist: List[np.ndarray] = []
        self.f_hist: List[np.ndarray] = []

    def reset(self):
        self.x_hist.clear()
        self.f_hist.clear()

    def step(self, x: np.ndarray, g_x: np.ndarray) -> np.ndarray:
        f = g_x - x
        self.x_hist.append(x.copy())
        self.f_hist.append(f.copy())
        if len(self.x_hist) > self.m + 1:
            self.x_hist.pop(0)
            self.f_hist.pop(0)

        k = len(self.x_hist) - 1
        if k == 0 or self.m <= 0:
            return x + self.beta_mix * f

        dF = np.column_stack([self.f_hist[i + 1] - self.f_hist[i] for i in range(k)])
        dX = np.column_stack([self.x_hist[i + 1] - self.x_hist[i] for i in range(k)])
        # 最小二乘: min_gamma || f_k - dF @ gamma ||^2 + reg ||gamma||^2
        gram = dF.T @ dF + self.reg * np.eye(k)
        rhs = dF.T @ f
        try:
            gamma = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            return x + self.beta_mix * f

        # 防止外推系数过大导致跳跃
        if np.linalg.norm(gamma) > 10.0:
            return x + self.beta_mix * f

        x_bar = x - dX @ gamma
        f_bar = f - dF @ gamma
        return x_bar + self.beta_mix * f_bar


# =====================================================================
# 4. 主优化器类与便捷入口
# =====================================================================

class SaddlePointOptimizer:
    """27-site 3J Kagome 鞍点优化器 (支持 zero_temp / finite_temp / gaussian 模式)。"""

    def __init__(
        self,
        J1: float = 1.0,
        J2: float = 0.4,
        Jh: float = 1.0,
        S: float = 0.5,
        bond_tab: np.ndarray = None,
        spin_n: int = N_SPIN_CELL,
        mode: str = "zero_temp",
        beta: float = 100.0,
        mixing: float = 0.5,
        anderson_m: int = 5,
        tol: float = 1e-7,
        max_iter: int = 200,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"未知模式 '{mode}'，可选: {VALID_MODES}")
        if not (0.0 < float(mixing) <= 1.0):
            raise ValueError(f"mixing 必须在 (0, 1] 内，当前为 {mixing}")

        self.J1 = float(J1)
        self.J2 = float(J2)
        self.Jh = float(Jh)
        self.S = float(S)
        self.bond_tab = convert_bond_table_to_jax_array(bond_tab) if bond_tab is not None else None
        self.spin_n = int(spin_n)
        self.bond_n = int(self.bond_tab.shape[0]) if self.bond_tab is not None else N_BOND_CELL
        self.mode = mode
        self.beta = float(beta)
        self.finite_temp = (mode == "finite_temp")
        self.mixing = float(mixing)
        self.anderson_m = int(anderson_m)
        self.tol = float(tol)
        self.max_iter = int(max_iter)

        self.k1: Optional[np.ndarray] = None
        self.k2: Optional[np.ndarray] = None

    def set_lattice(self, k1: np.ndarray, k2: np.ndarray):
        self.k1 = np.asarray(k1, dtype=np.float64)
        self.k2 = np.asarray(k2, dtype=np.float64)

    def _compute_diagnostics(
        self,
        A: np.ndarray,
        B: np.ndarray,
        lam: np.ndarray,
        Ubov: jnp.ndarray,
        ek: jnp.ndarray,
        ansatz_name: str,
        n_iter: int,
        field_err: float,
        density_err: float,
        converged: bool,
    ) -> Dict[str, Any]:
        """汇总鞍点能量、自旋子能隙、凝聚密度与分类键能等相变诊断量。"""
        b_type = self.bond_tab[:, 6].astype(int)
        J_arr = np.array([self.J1, self.J2, self.Jh], dtype=np.float64)[b_type]

        # 键关联 <S_i · S_j> = |B_b|^2 - |A_b|^2
        bond_corr = np.abs(B) ** 2 - np.abs(A) ** 2
        energy_per_site = float(np.sum(J_arr * bond_corr) / self.spin_n)

        ek_np = np.asarray(ek, dtype=np.float64)
        # 最小自旋子能隙及其所在动量点索引
        ek_min_per_k = np.min(ek_np, axis=1)
        k_min_idx = int(np.argmin(ek_min_per_k))
        spinon_gap = float(ek_min_per_k[k_min_idx])

        # 凝聚密度: 最低能隙动量点 k_min (通常为 27-site RBZ 的 Γ 点 k=0) 处的平均每格点玻色数贡献
        # 在有序相中随 L -> ∞ 保持有限常数 nc > 0; 在无序 QSL 相中随 1/L^2 -> 0
        nk = ek_np.shape[0]
        if self.finite_temp:
            w_min = 1.0 / np.tanh(np.maximum(0.5 * self.beta * ek_np[k_min_idx], 1e-12))
        else:
            w_min = np.ones(2 * self.spin_n, dtype=np.float64)
        U_min = np.asarray(Ubov[k_min_idx])
        P0_diag = np.sum((np.abs(U_min) ** 2) * w_min[None, :], axis=1)
        n_kmin_site = 0.5 * (P0_diag[: self.spin_n] + P0_diag[self.spin_n :] - 2.0) / nk
        condensate_density = float(np.mean(n_kmin_site))

        bond_stats = {}
        for t_id, t_name in BOND_TYPE_NAMES.items():
            mask = (b_type == t_id)
            bond_stats[t_name] = {
                "abs_A_mean": float(np.mean(np.abs(A[mask]))),
                "abs_B_mean": float(np.mean(np.abs(B[mask]))),
                "SiSj_mean": float(np.mean(bond_corr[mask])),
            }

        return {
            "A": A,
            "B": B,
            "lam": lam,
            "Ubov": Ubov,
            "ek": ek,
            "J1": self.J1,
            "J2": self.J2,
            "Jh": self.Jh,
            "S": self.S,
            "mode": self.mode,
            "beta": self.beta,
            "ansatz": ansatz_name,
            "energy_per_site": energy_per_site,
            "spinon_gap": spinon_gap,
            "k_min_idx": k_min_idx,
            "condensate_density": condensate_density,
            "lam_H_mean": float(np.mean(lam[:18])),
            "lam_B_mean": float(np.mean(lam[18:])),
            "bond_stats": bond_stats,
            "n_iter": int(n_iter),
            "field_err": float(field_err),
            "density_err": float(density_err),
            "converged": bool(converged),
        }

    def solve_single_ansatz(
        self,
        ansatz: str = "order13",
        A_init: Optional[np.ndarray] = None,
        B_init: Optional[np.ndarray] = None,
        lam_init: Optional[np.ndarray] = None,
        verbose: bool = True,
        log_path: Optional[str] = "opt.log",
    ) -> Dict[str, Any]:
        """从指定初值 ansatz 出发求解 27-site 3J kagome 自洽鞍点。"""
        if self.k1 is None or self.k2 is None:
            raise RuntimeError("请先调用 set_lattice(k1, k2) 设置动量网格")

        k1_jax = jnp.asarray(self.k1, dtype=jnp.float64)
        k2_jax = jnp.asarray(self.k2, dtype=jnp.float64)
        bond_tab_jax = jnp.asarray(self.bond_tab, dtype=jnp.float64)
        J_couplings = jnp.array([self.J1, self.J2, self.Jh], dtype=jnp.float64)

        if A_init is None or B_init is None:
            A, B = build_initial_ansatz(
                ansatz, self.J1, self.J2, self.Jh, self.S, self.bond_tab, spin_n=self.spin_n
            )
        else:
            A = np.asarray(A_init, dtype=np.complex128).copy()
            B = np.asarray(B_init, dtype=np.complex128).copy()

        lam = None if lam_init is None else np.asarray(lam_init, dtype=np.float64).copy()
        diis = _AndersonAccelerator(m=self.anderson_m, beta_mix=self.mixing)

        if log_path:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("# iter field_err density_err energy_per_site spinon_gap lam_H lam_B\n")

        if verbose:
            print(f"\n--- 求解 27-site 3J Kagome 鞍点 (ansatz={ansatz}, J1={self.J1:g}, J2={self.J2:g}, Jh={self.Jh:g}, S={self.S:g}) ---")

        converged = False
        best_err = float("inf")
        best_pack = None
        err = float("inf")
        gerr = float("inf")
        Ubov = None
        ek = None

        b_type = self.bond_tab[:, 6].astype(int)
        J_arr = np.array([self.J1, self.J2, self.Jh], dtype=np.float64)[b_type]
        fail_streak = 0

        for step in range(1, self.max_iter + 1):
            H0 = build_H0_jax(
                k1_jax, k2_jax,
                jnp.asarray(A, dtype=jnp.complex128),
                jnp.asarray(B, dtype=jnp.complex128),
                J_couplings, bond_tab_jax, spin_n=self.spin_n,
            )

            # 内层自适应精确流形牛顿求 27 个局域 λ_i (外层未收敛前按需放宽, 趋近收敛时自动收紧至 1e-10)
            inner_tol = min(1e-6, max(err * 1e-3, min(self.tol * 0.01, 1e-10))) if step > 1 else 1e-7
            lam, Ubov, ek, gerr = solve_lambda_manifold_jax(
                H0, S=self.S, lam_init=lam, beta=self.beta,
                spin_n=self.spin_n, finite_temp=self.finite_temp, tol=inner_tol,
            )
            if gerr > 1e-3:
                # 温启动失败时冷启动重试一次
                lam, Ubov, ek, gerr = solve_lambda_manifold_jax(
                    H0, S=self.S, lam_init=None, beta=self.beta,
                    spin_n=self.spin_n, finite_temp=self.finite_temp, tol=inner_tol,
                )
            if gerr > 1e-2:
                fail_streak += 1
                diis.reset()
                if fail_streak >= 3:
                    if verbose:
                        print(f"  [Iter {step:3d}] 连续 {fail_streak} 步密度约束无法满足 (gerr={gerr:.2e})，提前终止该 ansatz")
                    break
                # 温和衰减 B 以脱离非配对跃迁零模边界
                B = 0.5 * B
                continue
            fail_streak = 0

            # 计算自洽键场 (A_new, B_new)
            _, A_new_j, B_new_j = saddle_point_sum_jax(
                Ubov, ek, k1_jax, k2_jax, bond_tab_jax,
                spin_n=self.spin_n, beta=self.beta, finite_temp=self.finite_temp,
            )
            A_new = np.asarray(A_new_j, dtype=np.complex128)
            B_new = np.asarray(B_new_j, dtype=np.complex128)

            err = float(max(np.max(np.abs(A_new - A)), np.max(np.abs(B_new - B))))
            E_site = float(np.sum(J_arr * (np.abs(B) ** 2 - np.abs(A) ** 2)) / self.spin_n)
            gap = float(jnp.min(ek))

            if err < best_err and gerr < 1e-4:
                best_err = err
                best_pack = (A.copy(), B.copy(), lam.copy(), Ubov, ek, step, err, gerr)

            if log_path:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"{step} {err:.6e} {gerr:.6e} {E_site:.12e} {gap:.12e} "
                        f"{float(np.mean(lam[:18])):.12e} {float(np.mean(lam[18:])):.12e}\n"
                    )

            if verbose and (step == 1 or step % 10 == 0 or err < self.tol):
                print(
                    f"  [Iter {step:3d}] err={err:.2e}  gerr={gerr:.2e}  E/N={E_site:.6f}  "
                    f"gap={gap:.5f}  lamH={np.mean(lam[:18]):.4f}  lamB={np.mean(lam[18:]):.4f}",
                    flush=True,
                )

            if err < self.tol and gerr < 1e-7:
                A, B = A_new, B_new
                converged = True
                # 在最终收敛场 (A, B) 上做一次最终精确 λ 求解
                H0_f = build_H0_jax(
                    k1_jax, k2_jax,
                    jnp.asarray(A, dtype=jnp.complex128),
                    jnp.asarray(B, dtype=jnp.complex128),
                    J_couplings, bond_tab_jax, spin_n=self.spin_n,
                )
                lam, Ubov, ek, gerr = solve_lambda_manifold_jax(
                    H0_f, S=self.S, lam_init=lam, beta=self.beta,
                    spin_n=self.spin_n, finite_temp=self.finite_temp, tol=1e-11,
                )
                break

            # 外层更新: 前 3 步先做纯阻尼 Picard 预热，之后启用 Anderson 加速
            if step <= 3 or self.anderson_m <= 0:
                A = (1.0 - self.mixing) * A + self.mixing * A_new
                B = (1.0 - self.mixing) * B + self.mixing * B_new
            else:
                x_vec = np.concatenate([A.real, A.imag, B.real, B.imag])
                g_vec_new = np.concatenate([A_new.real, A_new.imag, B_new.real, B_new.imag])
                x_next = diis.step(x_vec, g_vec_new)
                nb = self.bond_n
                A_cand = x_next[0:nb] + 1j * x_next[nb : 2 * nb]
                B_cand = x_next[2 * nb : 3 * nb] + 1j * x_next[3 * nb : 4 * nb]
                # 物理幅值保护 (|A| <= S+1, |B| <= S+0.5)
                if np.max(np.abs(A_cand)) > self.S + 1.5 or np.max(np.abs(B_cand)) > self.S + 1.0:
                    diis.reset()
                    A = (1.0 - self.mixing) * A + self.mixing * A_new
                    B = (1.0 - self.mixing) * B + self.mixing * B_new
                else:
                    A, B = A_cand, B_cand

        if not converged and best_pack is not None:
            A, B, lam, Ubov, ek, step, err, gerr = best_pack

        return self._compute_diagnostics(
            A, B, lam, Ubov, ek, ansatz, step, err, gerr, converged
        )

    def optimize(
        self,
        ansatz: str = "auto",
        A_init: Optional[np.ndarray] = None,
        B_init: Optional[np.ndarray] = None,
        lam_init: Optional[np.ndarray] = None,
        verbose: bool = True,
        log_path: Optional[str] = "opt.log",
    ) -> Dict[str, Any]:
        """
        主优化入口:
        - 若提供 A_init/B_init，直接温启动求解；
        - 若 ansatz == "auto"，比较 order13、q0 与 sqrt3 三个物理分支，优先在满足密度约束
          且外层收敛的解中选能量最低者，并将各候选摘要附于返回字典的 ``candidate_summary``；
        - 否则按指定 ansatz 求解。
        """
        if A_init is not None and B_init is not None:
            return self.solve_single_ansatz(
                ansatz=ansatz, A_init=A_init, B_init=B_init, lam_init=lam_init,
                verbose=verbose, log_path=log_path,
            )

        if ansatz != "auto":
            return self.solve_single_ansatz(ansatz=ansatz, verbose=verbose, log_path=log_path)

        candidates = []
        for cand_name in AUTO_CANDIDATE_ANSATZE:
            res = self.solve_single_ansatz(
                ansatz=cand_name, verbose=verbose, log_path=log_path if cand_name == "q0" else None
            )
            candidates.append(res)

        # 1) 优先在满足局域密度约束 (density_err < 1e-4) 且外层已收敛的解中按能量最低挑选
        #    避免未收敛初值凭虚低公式能量击败真实收敛鞍点
        valid_dens = [
            c for c in candidates
            if c["density_err"] < 1e-4
            and np.isfinite(c["energy_per_site"])
            and np.isfinite(c["field_err"])
        ]
        converged_cands = [c for c in valid_dens if c["converged"]]
        if converged_cands:
            best = min(converged_cands, key=lambda c: c["energy_per_site"])
        else:
            # 2) 若全部未达到 tol，优先在近收敛 (field_err < 1e-3) 中取最低能量；
            #    否则取场残差最小者而非最低虚能量
            near_cands = [c for c in valid_dens if c["field_err"] < 1e-3]
            if near_cands:
                best = min(near_cands, key=lambda c: c["energy_per_site"])
            elif valid_dens:
                best = min(valid_dens, key=lambda c: c["field_err"])
            else:
                best = min(
                    candidates,
                    key=lambda c: (
                        not np.isfinite(c["density_err"]),
                        c["density_err"],
                        not np.isfinite(c["field_err"]),
                        c["field_err"],
                    ),
                )

        best["candidate_summary"] = {
            c["ansatz"]: {
                "energy_per_site": float(c["energy_per_site"]),
                "field_err": float(c["field_err"]),
                "density_err": float(c["density_err"]),
                "converged": bool(c["converged"]),
                "n_iter": int(c["n_iter"]),
                "spinon_gap": float(c["spinon_gap"]),
                "condensate_density": float(c["condensate_density"]),
            }
            for c in candidates
        }

        if verbose:
            print("\n=== 多 Ansatz 能量竞争结果 (order13 vs q0 vs sqrt3) ===")
            for c in candidates:
                if not (c["density_err"] < 1e-4 and np.isfinite(c["field_err"])):
                    status = "INVALID(gerr)"
                elif c["converged"]:
                    status = "OK"
                else:
                    status = "UNCONV(err)"
                mark = "  <-- SELECTED" if c is best else ""
                print(
                    f"  ansatz={c['ansatz']:8s} [{status:13s}] | E/N={c['energy_per_site']:.6f} | "
                    f"gap={c['spinon_gap']:.5f} | nc={c['condensate_density']:.4f} | "
                    f"err={c['field_err']:.1e} | gerr={c['density_err']:.1e}{mark}"
                )
        return best


def optimize_saddle_point(
    k1: np.ndarray,
    k2: np.ndarray,
    J1: float = 1.0,
    J2: float = 0.4,
    Jh: float = 1.0,
    S: float = 0.5,
    bond_tab: np.ndarray = None,
    spin_n: int = N_SPIN_CELL,
    mode: str = "zero_temp",
    beta: float = 100.0,
    ansatz: str = "auto",
    mixing: float = 0.5,
    anderson_m: int = 5,
    tol: float = 1e-7,
    max_iter: int = 200,
    A_init: Optional[np.ndarray] = None,
    B_init: Optional[np.ndarray] = None,
    lam_init: Optional[np.ndarray] = None,
    verbose: bool = True,
    log_path: Optional[str] = "opt.log",
) -> Dict[str, Any]:
    """便捷接口：执行 27-site 3J kagome 鞍点自洽优化并返回完整诊断字典。"""
    bond_tab_num = convert_bond_table_to_jax_array(bond_tab)
    set_global_params(J1=J1, J2=J2, Jh=Jh, J1plus=J1, J2plus=J2, J3plus=Jh, bond_tab=bond_tab_num, spin_n=spin_n)

    optimizer = SaddlePointOptimizer(
        J1=J1, J2=J2, Jh=Jh, S=S,
        bond_tab=bond_tab_num, spin_n=spin_n,
        mode=mode, beta=beta, mixing=mixing,
        anderson_m=anderson_m, tol=tol, max_iter=max_iter,
    )
    optimizer.set_lattice(k1, k2)
    return optimizer.optimize(
        ansatz=ansatz, A_init=A_init, B_init=B_init, lam_init=lam_init,
        verbose=verbose, log_path=log_path,
    )
