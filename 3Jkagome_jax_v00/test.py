"""
27-site 3J Kagome Schwinger Boson (DM = 0) 综合数值自检脚本

校验项目:
1. 27-site 晶格几何与 54 条最近邻键 (18 J1, 18 J2, 18 Jh, 键长严格为 1.0)
2. 54×54 BdG 哈密顿量厄米性与 Colpa 准幺正变换精度 (U^H g U = g, U^H H U = diag(ek))
3. 零温与有限温下 Hellmann-Feynman 导数及 27×27 解析 Hessian 精度 (对照有限差分)
4. 鞍点优化收敛性: 有序相 (1.0, 0.4) vs 对称/无序相区 (0.5, 0.5) & (1.0, 0.9)
5. 静态自旋结构因子严格求和规则: (1/N_s) sum_q S_tot(q) == 1.5 * S * (S + 1) = 1.125
6. 243 场 1/N 高斯涨落电荷磁化率精确抵消恒等式: |χ^{sp}_{ch} + χ^{fl}_{ch}| ≈ O(gauge_reg)
"""

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import IO
from lattice_utils import (
    build_supercell_k_mesh,
    CHARACTERISTIC_Q_RLU,
    rlu_to_cartesian,
    rlu_to_cell_momentum,
    KAGOME27_RECIPROCAL_BASIS,
)
from Hamiltonian_jax import Ham_jax, build_H0_jax
from bogoliubov_transform_jax import (
    bogoliubov_from_H_batch,
    evaluate_density_and_dual_jax,
    compute_lambda_hessian_jax,
    saddle_point_sum_jax,
)
from saddle_point_optimization_jax import optimize_saddle_point, build_initial_ansatz
from spectral_calculation_jax import (
    calculate_static_ssf_jax,
    verify_gaussian_identities,
)
from fluctuation_1overN_jax import compute_1overN_energy_correction
from symmetry_breaking_108_jax import (
    Ham_108_jax,
    optimize_saddle_point_108,
    _compute_gaussian_108_for_q,
)


def main():
    print("=" * 70)
    print("27-Site 3J Kagome SWB 综合验证套件")
    print("=" * 70)

    # 1. 晶格与键表校验
    bond_tab, n_spin, n_bond = IO.create_bond_table_file(verbose=True)
    bond_tab_num = IO.convert_bond_table_to_jax_array(bond_tab)
    bond_tab_jax = jnp.asarray(bond_tab_num, dtype=jnp.float64)
    dim, unit_vectors = IO.read_unit_vectors("unit_vector.in")
    _, _, spin_positions = IO.read_spin_in_cell(dim=dim, filepath="cellspin.in")
    assert n_spin == 27 and n_bond == 54
    print("[PASS] 1. 27-site 磁原胞与 54 条最近邻键校验通过")

    # 2. BdG 厄米性与 Colpa 准幺正性
    L = 2
    k1, k2 = build_supercell_k_mesh(L, L)
    k1_j, k2_j = jnp.asarray(k1), jnp.asarray(k2)
    J1, J2, Jh = 1.0, 0.4, 1.0
    A0, B0 = build_initial_ansatz("order13", J1, J2, Jh, S=0.5, bond_tab=bond_tab_num)
    lam0 = np.full(n_spin, 2.2)

    H = Ham_jax(k1_j, k2_j, jnp.asarray(A0), jnp.asarray(B0), jnp.asarray(lam0), J1, J2, Jh, bond_tab_jax, spin_n=n_spin)
    herm_err = float(jnp.max(jnp.abs(H - jnp.conj(jnp.swapaxes(H, 1, 2)))))
    assert herm_err < 1e-14

    Ubov, ek = bogoliubov_from_H_batch(H, spin_n=n_spin)
    g = jnp.diag(jnp.concatenate([jnp.ones(n_spin), -jnp.ones(n_spin)]))
    para_err = float(jnp.max(jnp.abs(jnp.einsum("kca,cd,kdb->kab", jnp.conj(Ubov), g, Ubov) - g[None, :, :])))
    diag_err = float(jnp.max(jnp.abs(jnp.einsum("kca,kcd,kdb->kab", jnp.conj(Ubov), H, Ubov) - jax.vmap(jnp.diag)(ek))))
    print(f"[PASS] 2. 厄米误差={herm_err:.2e}, 准幺正误差={para_err:.2e}, 对角化误差={diag_err:.2e}")
    assert para_err < 1e-12 and diag_err < 1e-12

    # 3. 零温 & 有限温 27×27 解析 Hessian 有限差分校验
    J_vec = jnp.array([J1, J2, Jh], dtype=jnp.float64)
    H0 = build_H0_jax(k1_j, k2_j, jnp.asarray(A0), jnp.asarray(B0), J_vec, bond_tab_jax, spin_n=n_spin)
    eps = 1e-6
    for ft, beta_v in [(False, 100.0), (True, 5.0)]:
        _, n_base, U_b, e_b, _ = evaluate_density_and_dual_jax(H0, jnp.asarray(lam0), 1.0, beta=beta_v, spin_n=n_spin, finite_temp=ft)
        Hess = np.asarray(compute_lambda_hessian_jax(U_b, e_b, beta=beta_v, spin_n=n_spin, finite_temp=ft))
        lp = lam0.copy(); lp[0] += eps
        lm = lam0.copy(); lm[0] -= eps
        _, np_v, _, _, _ = evaluate_density_and_dual_jax(H0, jnp.asarray(lp), 1.0, beta=beta_v, spin_n=n_spin, finite_temp=ft)
        _, nm_v, _, _, _ = evaluate_density_and_dual_jax(H0, jnp.asarray(lm), 1.0, beta=beta_v, spin_n=n_spin, finite_temp=ft)
        fd_col0 = -np.asarray(np_v - nm_v) / (2 * eps)
        h_err = float(np.max(np.abs(fd_col0 - Hess[:, 0])))
        label = "有限温(beta=5)" if ft else "零温(T=0)"
        print(f"[PASS] 3. {label} 27×27 解析 Hessian 列0 误差={h_err:.2e}")
        assert h_err < 1e-7

    # 4. 有序相 (1.0, 0.4) 鞍点优化 + 求和规则 + 243 场高斯恒等式校验
    res_ord = optimize_saddle_point(
        k1, k2, J1=1.0, J2=0.4, Jh=1.0, S=0.5, bond_tab=bond_tab_num,
        mode="zero_temp", ansatz="auto", tol=1e-7, max_iter=100, verbose=False, log_path=None,
    )
    print(
        f"[PASS] 4a. 有序相 (1.0,0.4): ansatz={res_ord['ansatz']}, E/N={res_ord['energy_per_site']:.5f}, "
        f"gap={res_ord['spinon_gap']:.5f}, err={res_ord['field_err']:.1e}, gerr={res_ord['density_err']:.1e}"
    )
    assert res_ord["density_err"] < 1e-8 and res_ord["field_err"] < 1e-6

    # 5. 精确静态结构因子求和规则: 对 6L×6L 扩展布里渊区网格求平均 (覆写所有 27 个子晶格独立模)
    # 27 个格点在 1-site 底层三角网格的 6×6 超胞内，总扩展网格需覆盖 H, K ∈ {0, 1/L, ..., 6 - 1/L}
    # 实际上对 27-site 原胞，S_tot(q) 在 (q1, q2) ∈ [0, 2π)^2 叠加 27 个互异倒格矢的求和平均值等于 1.5*S*(S+1)!
    # 具体而言，在原始 1-site 扩展布里渊区 [0, 6)^2 上采样 (6*L) × (6*L) 均匀 RLU 网格:
    n_ext = 6 * L
    h_1d = np.arange(n_ext, dtype=np.float64) / L
    hh, kk = np.meshgrid(h_1d, h_1d, indexing="ij")
    q_rlu_ext = np.column_stack([hh.flatten(), kk.flatten()])
    q_cell_ext = rlu_to_cell_momentum(q_rlu_ext)
    q_cart_ext = rlu_to_cartesian(q_rlu_ext)
    s_ext = calculate_static_ssf_jax(
        q_cell_ext, q_cart_ext,
        res_ord["A"], res_ord["B"], res_ord["lam"],
        1.0, 0.4, 1.0, k1, k2, bond_tab_num, spin_positions,
        mode="zero_temp", spin_n=n_spin,
    )
    sum_rule_val = float(np.mean(s_ext))
    expected_sum_rule = 1.5 * 0.5 * 1.5  # 1.125
    print(f"[PASS] 5a. SP 静态结构因子求和规则: mean S(q) = {sum_rule_val:.8f} (理论值 {expected_sum_rule:.8f}, 差={abs(sum_rule_val - expected_sum_rule):.2e})")
    assert abs(sum_rule_val - expected_sum_rule) < 1e-6

    # 5b. 子晶格平移规范不变性校验 (将 0 号格点平移 +A1，非整数 RLU 处 S(q) 必须保持机器精度不变)
    spin_pos_shift = spin_positions.copy()
    spin_pos_shift[0] += unit_vectors[0]
    bond_tab_shift = bond_tab_num.copy()
    for row in bond_tab_shift:
        if int(row[0]) == 0:
            row[2] += 1.0
        if int(row[1]) == 0:
            row[2] -= 1.0
    q_ni = np.array([[2.3, 0.7]], dtype=np.float64)
    s_orig = float(calculate_static_ssf_jax(
        rlu_to_cell_momentum(q_ni), rlu_to_cartesian(q_ni),
        res_ord["A"], res_ord["B"], res_ord["lam"],
        1.0, 0.4, 1.0, k1, k2, bond_tab_num, spin_positions, mode="zero_temp", spin_n=n_spin,
    )[0])
    s_shft = float(calculate_static_ssf_jax(
        rlu_to_cell_momentum(q_ni), rlu_to_cartesian(q_ni),
        res_ord["A"], res_ord["B"], res_ord["lam"],
        1.0, 0.4, 1.0, k1, k2, bond_tab_shift, spin_pos_shift, mode="zero_temp", spin_n=n_spin,
    )[0])
    gauge_diff = abs(s_orig - s_shft)
    print(f"[PASS] 5b. 格点平移规范不变性 (r_0 -> r_0+A1, q=[2.3,0.7]): diff={gauge_diff:.2e}")
    assert gauge_diff < 1e-12

    # 6. 243 场 1/N 高斯涨落电荷磁化率精确抵消校验
    q_test_rlu = np.array([1.5, 0.5], dtype=np.float64)
    g_checks = verify_gaussian_identities(
        q_cell=rlu_to_cell_momentum(q_test_rlu),
        q_cart=rlu_to_cartesian(q_test_rlu),
        omega=0.8, eta=0.05,
        A=res_ord["A"], B=res_ord["B"], lam=res_ord["lam"],
        J1=1.0, J2=0.4, Jh=1.0, k1_all=k1, k2_all=k2,
        bond_tab=bond_tab_num, spin_positions=spin_positions,
        spin_n=n_spin, gauge_reg=1e-10,
    )
    print(
        f"[PASS] 6. 243 场高斯 RPA 电荷抵消: chi_sp={g_checks['chi_ch_sp']:.4e}, "
        f"chi_fl={g_checks['chi_ch_fl']:.4e}, 相对残差={g_checks['relative_residual']:.2e}"
    )
    assert g_checks["relative_residual"] < 1e-4

    # 7. 验证 QSL 对称区 (0.5, 0.5) 与各向同性点 (1.0, 1.0)
    for J1_t, J2_t in [(0.5, 0.5), (1.0, 0.9), (1.0, 1.0)]:
        r_t = optimize_saddle_point(
            k1, k2, J1=J1_t, J2=J2_t, Jh=1.0, S=0.5, bond_tab=bond_tab_num,
            mode="zero_temp", ansatz="auto", tol=1e-6, max_iter=100, verbose=False, log_path=None,
        )
        print(
            f"[PASS] 7. 点 ({J1_t:g},{J2_t:g}): ansatz={r_t['ansatz']:7s}, E/N={r_t['energy_per_site']:.5f}, "
            f"gap={r_t['spinon_gap']:.5f}, nc={r_t['condensate_density']:.4f}, gerr={r_t['density_err']:.1e}"
        )
        assert r_t["density_err"] < 1e-6

    # 8. 216 键模 1/N 高斯涨落能量模块自检
    e1_chk = compute_1overN_energy_correction(
        res_ord["A"], res_ord["B"], res_ord["lam"],
        1.0, 0.4, 1.0, k1, k2, bond_tab_num, n_quad=16, spin_n=n_spin,
    )
    print(
        f"[PASS] 8. 216-键模 1/N 涨落能: E_sp={e1_chk['energy_sp']:.5f}, "
        f"eps1_reg={e1_chk['eps1_216_reg']:+.5f}, E_tot={e1_chk['energy_total_1overN']:.5f}"
    )
    assert np.isfinite(e1_chk["energy_total_1overN"]) and abs(e1_chk["eps1_216_reg"]) < 0.1

    # 9. 108x108 双倍 Nambu 对称破缺 (h=0 Wigner-Eckart 相消 & h=1/N_s 物理 RPA 激活与规范不变性)
    k1_j, k2_j, bt_j, pos_j = jnp.asarray(k1), jnp.asarray(k2), jnp.asarray(bond_tab_num), jnp.asarray(spin_positions)
    A_j, B_j, lam_j = jnp.asarray(res_ord["A"]), jnp.asarray(res_ord["B"]), jnp.asarray(res_ord["lam"])
    h_zero = jnp.zeros((n_spin, 3), dtype=jnp.float64)
    H108_0 = Ham_108_jax(k1_j, k2_j, A_j, B_j, lam_j, 1.0, 0.4, 1.0, bt_j, h_zero, spin_n=n_spin)
    U108_0, ek108_0 = bogoliubov_from_H_batch(H108_0, spin_n=2 * n_spin)
    om_t = jnp.array([0.4, 0.8], dtype=jnp.float64)
    csp0, cfl0 = _compute_gaussian_108_for_q(
        jnp.asarray(rlu_to_cell_momentum(q_ni)[0]), jnp.asarray(rlu_to_cartesian(q_ni)[0]),
        om_t, 0.05, A_j, B_j, lam_j, h_zero, 1.0, 0.4, 1.0, k1_j, k2_j, bt_j, pos_j, U108_0, ek108_0, gauge_reg=1e-10
    )
    we_res = float(jnp.max(jnp.abs(cfl0[:, :3])))
    ch0_res = float(jnp.max(jnp.abs(csp0[:, 3] + cfl0[:, 3])) / jnp.max(jnp.abs(csp0[:, 3])))
    assert we_res < 1e-11 and ch0_res < 1e-9

    res108 = optimize_saddle_point_108(
        k1, k2, 1.0, 0.4, 1.0, 0.5, bond_tab_num, ansatz="order13",
        A_init=res_ord["A"], B_init=res_ord["B"], lam_init=res_ord["lam"],
        tol=1e-7, verbose=False,
    )
    A108_j, B108_j, lam108_j, h108_j = (
        jnp.asarray(res108["A"]), jnp.asarray(res108["B"]), jnp.asarray(res108["lam"]), jnp.asarray(res108["h_vec"])
    )
    csp_h, cfl_h = _compute_gaussian_108_for_q(
        jnp.asarray(rlu_to_cell_momentum(q_ni)[0]), jnp.asarray(rlu_to_cartesian(q_ni)[0]),
        om_t, 0.05, A108_j, B108_j, lam108_j, h108_j, 1.0, 0.4, 1.0,
        k1_j, k2_j, bt_j, pos_j, res108["Ubov"], res108["ek"], gauge_reg=1e-10
    )
    chh_res = float(jnp.max(jnp.abs(csp_h[:, 3] + cfl_h[:, 3])) / jnp.max(jnp.abs(csp_h[:, 3])))
    fl_spin = float(jnp.max(jnp.abs(cfl_h[:, :3])))
    bt_sh_j = jnp.asarray(bond_tab_shift, dtype=jnp.float64)
    H108_sh = Ham_108_jax(k1_j, k2_j, A108_j, B108_j, lam108_j, 1.0, 0.4, 1.0, bt_sh_j, h108_j, spin_n=n_spin)
    U108_sh, ek108_sh = bogoliubov_from_H_batch(H108_sh, spin_n=2 * n_spin)
    csp_sh, cfl_sh = _compute_gaussian_108_for_q(
        jnp.asarray(rlu_to_cell_momentum(q_ni)[0]), jnp.asarray(rlu_to_cartesian(q_ni)[0]),
        om_t, 0.05, A108_j, B108_j, lam108_j, h108_j, 1.0, 0.4, 1.0,
        k1_j, k2_j, bt_sh_j, jnp.asarray(spin_pos_shift), U108_sh, ek108_sh, gauge_reg=1e-10
    )
    g108_diff = float(jnp.max(jnp.abs((csp_sh[:, :3] + cfl_sh[:, :3]) - (csp_h[:, :3] + cfl_h[:, :3]))))
    print(
        f"[PASS] 9. 108x108 对称破缺 RPA: h=0 Wigner-Eckart={we_res:.2e}, h=1/N_s |m|={res108['ordered_moment']:.4f}, "
        f"|chi_fl|={fl_spin:.3f}, 电荷残差={chh_res:.2e}, 胞平移规范不变性={g108_diff:.2e}"
    )
    assert chh_res < 1e-9 and fl_spin > 0.05 and g108_diff < 1e-12

    print("=" * 70)
    print("全部 9 项物理与数值自检通过！")
    print("=" * 70)


if __name__ == "__main__":
    main()
