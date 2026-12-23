"""
主运行脚本 — 27-site 3J Kagome 色散关系、动态光谱与 2D 静态结构因子计算 (JAX 版本, DM = 0)

示例:
  # 1. 沿 kagome_test_DM_06.jl 的 [H, 0] 路径计算零温 SP 光谱 + 色散
  python run_spectra_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --path H0

  # 2. 沿 [1-(1/2)K, K] (MK) 路径计算并同时生成论文 Fig. 2 风格的 2D S(k) 热力图
  python run_spectra_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --path MK --static_2d

  # 3. 1/N 高斯涨落修正 (243 场 RPA)
  python run_spectra_calculation_jax.py --L1 3 --J1 1.0 --J2 0.4 --mode gaussian --batch_size 25
"""

import argparse
import os
import time
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from IO import (
    N_SPIN_CELL,
    create_bond_table_file,
    convert_bond_table_to_jax_array,
    read_unit_vectors,
    read_spin_in_cell,
    read_results_from_file,
)
from lattice_utils import (
    build_supercell_k_mesh,
    get_kagome3j_path,
    rlu_to_cartesian,
    rlu_to_cell_momentum,
    cartesian_to_rlu,
)
from bogoliubov_transform_jax import Bogoliubov_transform_2_jax
from spectral_calculation_jax import (
    calculate_spectral_jax_vectorized,
    calculate_static_ssf_jax,
    VALID_MODES,
)
from symmetry_breaking_108_jax import (
    optimize_saddle_point_108,
    calculate_spectral_108_rpa,
)
from visualization import (
    plot_dispersion,
    plot_multiple_spectral_channels,
    plot_static_ssf_2d,
)
from run_swb_calculation_jax import set_device_config, default_saddle_point_filename


def run_spectra_calculation_jax(
    saddle_data: dict,
    path_name: str = "H0",
    n_k_per_seg: int = 20,
    mode: str = "zero_temp",
    beta: float = 100.0,
    eta: float = 0.03,
    d_omega: float = 0.02,
    max_omega: float = 2.5,
    batch_size: int = 80,
    static_2d: bool = False,
    n_grid_2d: int = 33,
    h_field: float = -1.0,
    device: str = "auto",
    verbose: bool = True,
) -> dict:
    """运行 27-site 3J kagome 色散、动态结构因子与可选 2D 静态结构因子计算。"""
    set_device_config(device)

    A = np.asarray(saddle_data["A"], dtype=np.complex128)
    B = np.asarray(saddle_data["B"], dtype=np.complex128)
    lam = np.asarray(saddle_data["lam"], dtype=np.float64)
    J1 = float(saddle_data["J1"])
    J2 = float(saddle_data["J2"])
    Jh = float(saddle_data["Jh"])
    S = float(saddle_data.get("S", 0.5))
    L1 = int(saddle_data["L1"])

    bond_tab, n_spin, _ = create_bond_table_file(verbose=False)
    bond_tab_num = convert_bond_table_to_jax_array(bond_tab)
    bond_tab_jax = jnp.asarray(bond_tab_num, dtype=jnp.float64)
    dim, _ = read_unit_vectors("unit_vector.in")
    _, _, spin_positions = read_spin_in_cell(dim=dim, filepath="cellspin.in")

    k1, k2 = build_supercell_k_mesh(L1, L1)

    os.makedirs("results", exist_ok=True)
    tag = f"3Jkag27_J1{J1:g}_J2{J2:g}_Jh{Jh:g}_L{L1}_{path_name}"
    if mode == "finite_temp":
        suffix = f"_ft_beta{beta:g}"
    elif mode == "gaussian":
        suffix = "_gaussian"
    elif mode == "gaussian_108":
        suffix = "_gaussian108"
    else:
        suffix = ""

    # 1. 高对称路径与 27 条自旋子色散能带
    q_rlu, q_dist, tick_pos, tick_labels = get_kagome3j_path(path_name=path_name, n_points_per_segment=n_k_per_seg)
    q_cell = rlu_to_cell_momentum(q_rlu)
    q_cart = rlu_to_cartesian(q_rlu)

    if verbose:
        print(f"步骤 1: 计算 27 条自旋子色散关系 (路径={path_name}, 共 {len(q_rlu)} 个 k 点)...")

    _, ek_path = Bogoliubov_transform_2_jax(
        q_cell[:, 0], q_cell[:, 1],
        jnp.asarray(A), jnp.asarray(B), jnp.asarray(lam),
        J1, J2, Jh, bond_tab_jax, spin_n=n_spin,
    )
    ek_bands = np.sort(np.real(np.asarray(ek_path[:, :n_spin])), axis=1)

    disp_png = f"results/dispersion_{tag}.png"
    plot_dispersion(
        q_dist, ek_bands, tick_pos, tick_labels,
        title=f"27-Site 3J Kagome Spinon Dispersion (J1={J1:g}, J2={J2:g}, Jh={Jh:g}, L={L1})",
        save_path=disp_png,
    )
    if verbose:
        print(f"  色散图已保存: {disp_png} (路径最小能隙 = {float(np.min(ek_bands)):.5f})")

    # 2. 动态自旋结构因子 S^{zz}(q, ω) 与 S_{tot}(q, ω) = 3 S^{zz}
    n_omega = max(2, int(round(max_omega / d_omega)))
    omega_idx = np.linspace(max(d_omega, 0.01), max_omega, n_omega)

    if verbose:
        print(f"步骤 2: 计算动态自旋结构因子 (mode={mode}, n_q={len(q_rlu)}, n_omega={n_omega}, eta={eta:g})...")
    t0 = time.time()
    if mode == "gaussian_108":
        ansatz_name = str(saddle_data.get("ansatz", "order13"))
        h_mag = None if h_field < 0 else float(h_field)
        res108 = optimize_saddle_point_108(
            k1, k2, J1, J2, Jh, S, bond_tab_num,
            ansatz=ansatz_name, h_mag=h_mag,
            A_init=A, B_init=B, lam_init=lam,
            tol=1e-7, verbose=verbose,
        )
        rpa108 = calculate_spectral_108_rpa(
            q_cell, q_cart, omega_idx, eta,
            res108["A"], res108["B"], res108["lam"], res108["h_vec"],
            J1, J2, Jh, k1, k2, bond_tab_num, spin_positions, spin_n=n_spin,
        )
        if verbose:
            print(
                f"  108x108 243-场 1/N RPA 完成 (耗时: {time.time() - t0:.2f}s, "
                f"h={res108['h_mag']:.3e}, |m|={res108['ordered_moment']:.4f}, "
                f"电荷抵消残差={rpa108['charge_rel_err']:.2e})"
            )
        spec_szz_T = rpa108["S_rpa_zz"]
        spec_tot_T = rpa108["S_rpa_tot"]
        vmax_sp = float(np.percentile(rpa108["S_sp_tot"], 99.0)) * 1.2 if np.max(rpa108["S_sp_tot"]) > 0 else 1.0
        vmax_rpa = float(np.percentile(spec_tot_T, 99.0)) * 1.2 if np.max(spec_tot_T) > 0 else 1.0
        spec_png = f"results/spectral_{tag}{suffix}.png"
        plot_multiple_spectral_channels(
            q_dist, omega_idx,
            [rpa108["S_sp_tot"], spec_tot_T],
            ["SP Total (108x108, h>0)", "1/N RPA Total (243-field)"],
            tick_pos, tick_labels,
            main_title=f"3J Kagome 108x108 SP vs 1/N RPA (J1={J1:g}, J2={J2:g}, Jh={Jh:g}, L={L1}, h={res108['h_mag']:.3e})",
            omega_range=(0.0, max_omega),
            intensity_ranges=[(0.0, vmax_sp), (0.0, vmax_rpa)],
            save_path=spec_png,
        )
        out_npz = f"results/spectral_RPA108_{tag}{suffix}.dat.npz"
        np.savez(
            out_npz,
            k_path=q_rlu, q_cart=q_cart, k_distances=q_dist, omega_idx=omega_idx,
            k_tick_positions=np.asarray(tick_pos, dtype=float), k_tick_labels=np.asarray(tick_labels),
            J1=J1, J2=J2, Jh=Jh, S=S, L1=L1, h_mag=res108["h_mag"],
            ordered_moment=res108["ordered_moment"], **rpa108,
        )
        if verbose:
            print(f"  已保存 108x108 RPA 全通道数据: {out_npz}")
        return {
            "dispersion_png": disp_png,
            "spectral_png": spec_png,
            "static_2d_png": None,
            "ek_bands": ek_bands,
            "spec_szz": spec_szz_T,
            "spec_tot": spec_tot_T,
            "rpa108": rpa108,
        }

    spec_szz = calculate_spectral_jax_vectorized(
        q_cell_path=q_cell, q_cart_path=q_cart,
        omega_array=omega_idx, eta=eta,
        A=A, B=B, lam=lam, J1=J1, J2=J2, Jh=Jh,
        k1_all=k1, k2_all=k2,
        bond_tab=bond_tab_num, spin_positions=spin_positions,
        batch_size=batch_size, beta=beta, mode=mode, spin_n=n_spin,
    )
    if verbose:
        print(f"  动态光谱计算完成 (耗时: {time.time() - t0:.2f}s)")

    spec_szz_T = spec_szz.T                # (n_omega, n_q)
    spec_tot_T = 3.0 * spec_szz_T          # DM=0, SU(2) 守恒: S_tot = Sxx + Syy + Szz = 3 Szz

    vmax_zz = float(np.percentile(spec_szz_T, 99.0)) * 1.2 if np.max(spec_szz_T) > 0 else 1.0
    vmax_tot = 3.0 * vmax_zz

    spec_png = f"results/spectral_{tag}{suffix}.png"
    plot_multiple_spectral_channels(
        q_dist, omega_idx,
        [spec_szz_T, spec_tot_T],
        ["Sz_Channel (= Sx = Sy)", "Total_Channel (3 × Sz)"],
        tick_pos, tick_labels,
        main_title=f"3J Kagome S(q, ω) (J1={J1:g}, J2={J2:g}, Jh={Jh:g}, L={L1}, mode={mode})",
        omega_range=(0.0, max_omega),
        intensity_ranges=[(0.0, vmax_zz), (0.0, vmax_tot)],
        save_path=spec_png,
    )

    # 保存 Sz 与 Total 通道数据
    for ch_name, ch_data in (("Sz_Channel", spec_szz_T), ("Total_Channel", spec_tot_T)):
        out_npz = f"results/spectral_{ch_name}_{tag}{suffix}.dat.npz"
        np.savez(
            out_npz,
            k_path=q_rlu,
            q_cart=q_cart,
            k_distances=q_dist,
            omega_idx=omega_idx,
            spectral_intensity=ch_data,
            k_tick_positions=np.asarray(tick_pos, dtype=float),
            k_tick_labels=np.asarray(tick_labels),
            J1=J1, J2=J2, Jh=Jh, S=S, L1=L1, mode=mode, beta=beta, path_name=path_name,
        )
        if verbose:
            print(f"  已保存 {ch_name} 数据: {out_npz}")

    # 3. 可选: 2D 布里渊区静态自旋结构因子 S(k_x/π, k_y/π) (对照论文 Fig. 2)
    static_2d_path = None
    if static_2d:
        if verbose:
            print(f"步骤 3: 计算 {n_grid_2d}×{n_grid_2d} 2D 静态结构因子 S(k) (k_x/π, k_y/π ∈ [-2, 2])...")
        t1 = time.time()
        grid_1d = np.linspace(-2.0, 2.0, n_grid_2d)
        kx_pi, ky_pi = np.meshgrid(grid_1d, grid_1d, indexing="xy")
        q_cart_2d = np.column_stack([kx_pi.flatten(), ky_pi.flatten()]) * np.pi
        q_rlu_2d = cartesian_to_rlu(q_cart_2d)
        q_cell_2d = rlu_to_cell_momentum(q_rlu_2d)

        s_tot_flat = calculate_static_ssf_jax(
            q_cell_2d, q_cart_2d, A, B, lam, J1, J2, Jh,
            k1, k2, bond_tab_num, spin_positions,
            beta=beta, mode=mode, spin_n=n_spin,
        )
        s_tot_2d = s_tot_flat.reshape(n_grid_2d, n_grid_2d)

        static_2d_path = f"results/static_ssf_2d_3Jkag27_J1{J1:g}_J2{J2:g}_Jh{Jh:g}_L{L1}{suffix}.png"
        plot_static_ssf_2d(
            kx_pi, ky_pi, s_tot_2d,
            title=f"3J Kagome Static S(k) (J1={J1:g}, J2={J2:g}, Jh={Jh:g}, L={L1})",
            save_path=static_2d_path,
        )
        np.savez(
            static_2d_path.replace(".png", ".npz"),
            kx_over_pi=kx_pi, ky_over_pi=ky_pi, s_tot_2d=s_tot_2d,
            J1=J1, J2=J2, Jh=Jh, S=S, L1=L1, mode=mode, beta=beta,
        )
        if verbose:
            print(f"  2D 静态 S(k) 计算完成 ({time.time() - t1:.2f}s) -> {static_2d_path}")

    return {
        "dispersion_png": disp_png,
        "spectral_png": spec_png,
        "static_2d_png": static_2d_path,
        "ek_bands": ek_bands,
        "spec_szz": spec_szz_T,
        "spec_tot": spec_tot_T,
    }


def main():
    parser = argparse.ArgumentParser(description="27-Site 3J Kagome 光谱与静态结构因子计算 (DM = 0)")
    parser.add_argument("--L1", type=int, default=4, help="超胞线性尺寸 (用于自动定位鞍点文件, 默认: 4)")
    parser.add_argument("--J1", type=float, default=1.0, help="耦合 J1 (默认: 1.0)")
    parser.add_argument("--J2", type=float, default=0.4, help="耦合 J2 (默认: 0.4)")
    parser.add_argument("--Jh", type=float, default=1.0, help="耦合 J_hex (默认: 1.0)")
    parser.add_argument("--S", type=float, default=0.5, help="自旋大小 S (默认: 0.5)")
    parser.add_argument("--mode", type=str, default="zero_temp", choices=list(VALID_MODES) + ["gaussian_108"],
                        help="光谱计算模式 (gaussian_108 启用 108x108 对称破缺 h>0 243-场 1/N RPA)")
    parser.add_argument("--h_field", type=float, default=-1.0,
                        help="gaussian_108 对称破缺钉扎场强 h (<0 时自动取 1/N_s)")
    parser.add_argument("--beta", type=float, default=100.0, help="逆温度 β=1/T (仅 finite_temp 生效)")
    parser.add_argument("--path", type=str, default="H0", choices=["H0", "MK", "extended"],
                        help="动量路径: H0 (默认, 同 kagome_test_DM_06.jl [H,0]), MK, extended")
    parser.add_argument("--n_k", type=int, default=20, help="每段路径采样点数 (默认: 20)")
    parser.add_argument("--eta", type=float, default=0.03, help="洛伦兹频率展宽 η (默认: 0.03)")
    parser.add_argument("--domega", type=float, default=0.02, help="频率步长 Δω (默认: 0.02)")
    parser.add_argument("--max_omega", type=float, default=2.5, help="最大频率 ω_max (默认: 2.5)")
    parser.add_argument("--batch_size", type=int, default=80, help="频率批处理大小 (默认: 80)")
    parser.add_argument("--static_2d", action="store_true", help="同时计算并绘制 2D 静态结构因子 S(k)")
    parser.add_argument("--n_grid_2d", type=int, default=33, help="2D 静态 S(k) 网格分辨率 (默认: 33)")
    parser.add_argument("--load", type=str, default="", help="手动指定鞍点 .npz/.dat 文件路径")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "cpu"], help="计算设备")
    parser.add_argument("--quiet", action="store_true", help="安静模式")

    args = parser.parse_args()

    load_mode = "zero_temp" if args.mode == "gaussian_108" else args.mode
    load_path = args.load or default_saddle_point_filename(
        args.L1, args.J1, args.J2, args.Jh, load_mode, args.beta, S=args.S
    )
    try:
        saddle_data = read_results_from_file(load_path)
    except FileNotFoundError:
        print(f"错误: 找不到鞍点文件 '{load_path}'")
        print(
            f"请先运行: python run_swb_calculation_jax.py --L1 {args.L1} "
            f"--J1 {args.J1:g} --J2 {args.J2:g} --Jh {args.Jh:g} --mode {args.mode}"
            + (f" --beta {args.beta:g}" if args.mode == "finite_temp" else "")
        )
        return

    run_spectra_calculation_jax(
        saddle_data=saddle_data,
        path_name=args.path,
        n_k_per_seg=args.n_k,
        mode=args.mode,
        beta=args.beta,
        eta=args.eta,
        d_omega=args.domega,
        max_omega=args.max_omega,
        batch_size=args.batch_size,
        static_2d=args.static_2d,
        n_grid_2d=args.n_grid_2d,
        h_field=args.h_field,
        device=args.device,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
