"""
主运行脚本 — 27-site 3J Kagome Schwinger Boson 鞍点计算与有序-无序相变扫描 (JAX 版本, DM = 0)

示例:
  # 1. 有序相 (1/3, 1/3) 单点计算 (例如 J1=1.0, J2=0.4, Jh=1.0, L1=4 -> 432 格点)
  python run_swb_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --Jh 1.0

  # 2. QSL 相区单点计算 (例如 J1=0.5, J2=0.5 或 J1=1.0, J2=0.9)
  python run_swb_calculation_jax.py --L1 4 --J1 0.5 --J2 0.5 --Jh 1.0

  # 3. 有限温计算 (beta = 10 -> T = 0.1 J_h)
  python run_swb_calculation_jax.py --L1 4 --J1 1.0 --J2 0.4 --mode finite_temp --beta 10

  # 4. 固定 J1=0.5 或 J1=1.0 扫描 J2, 捕捉从 (1/3, 1/3) 磁有序进入无序相的变化
  python run_swb_calculation_jax.py --L1 3 --J1 1.0 --scan_J2 0.2,0.4,0.6,0.75,0.85,0.9,1.0
"""

import argparse
import os
import time
from typing import List, Optional
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from IO import (
    N_SPIN_CELL,
    BOND_TYPE_NAMES,
    create_bond_table_file,
    convert_bond_table_to_jax_array,
    read_unit_vectors,
    read_spin_in_cell,
    write_results_to_file,
    read_results_from_file,
    plot_point_bond_check,
)
from lattice_utils import (
    build_supercell_k_mesh,
    CHARACTERISTIC_Q_RLU,
    rlu_to_cartesian,
    rlu_to_cell_momentum,
)
from saddle_point_optimization_jax import optimize_saddle_point, VALID_MODES, VALID_ANSATZE
from spectral_calculation_jax import calculate_static_ssf_jax
from fluctuation_1overN_jax import compute_1overN_energy_correction
from visualization import plot_phase_transition_scan


def set_device_config(device_type: str = "auto"):
    """设置 JAX 计算设备。"""
    if device_type == "cpu":
        jax.config.update("jax_platform_name", "cpu")
        print("强制使用 CPU 进行计算")
    elif device_type == "gpu":
        try:
            gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
            if gpu_devices:
                jax.config.update("jax_platform_name", "gpu")
                print("强制使用 GPU 进行计算")
            else:
                print("GPU 不可用，自动回退到 CPU")
                jax.config.update("jax_platform_name", "cpu")
        except Exception:
            jax.config.update("jax_platform_name", "cpu")
    print(f"当前默认后端: {jax.default_backend()}, 可用设备: {jax.devices()}\n")


def default_saddle_point_filename(
    L1: int, J1: float, J2: float, Jh: float, mode: str, beta: float, S: float = 0.5
) -> str:
    """生成规范化的 27-site 3J kagome 鞍点输出文件路径。"""
    s_tag = "" if abs(S - 0.5) < 1e-12 else f"_S{S:g}"
    base = f"results/swb_3Jkag27_J1{J1:g}_J2{J2:g}_Jh{Jh:g}{s_tag}_L{L1}"
    if mode == "finite_temp":
        return f"{base}_beta{beta:g}.npz"
    return f"{base}.npz"


def _parse_scan_values(spec: str) -> List[float]:
    """解析扫描参数字符串，支持 '0.2,0.4,0.6' 或 'start:stop:num'。"""
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(f"扫描范围格式应为 start:stop:num，收到 '{spec}'")
        return list(np.linspace(float(parts[0]), float(parts[1]), int(parts[2])))
    return [float(tok.strip()) for tok in spec.split(",") if tok.strip()]


def _compute_characteristic_ssf(
    res: dict,
    k1: np.ndarray,
    k2: np.ndarray,
    bond_tab: np.ndarray,
    spin_positions: np.ndarray,
) -> dict:
    """计算特征动量点 K1, K2, M1, M2 与 Q13=[2,0] 处的静态自旋结构因子。"""
    keys = ["K1", "K2", "M1", "M2", "Q13"]
    q_rlu = np.array([CHARACTERISTIC_Q_RLU[k] for k in keys], dtype=np.float64)
    q_cell = rlu_to_cell_momentum(q_rlu)
    q_cart = rlu_to_cartesian(q_rlu)
    vals = calculate_static_ssf_jax(
        q_cell, q_cart,
        res["A"], res["B"], res["lam"],
        res["J1"], res["J2"], res["Jh"],
        k1, k2, bond_tab, spin_positions,
        beta=res["beta"], mode=res["mode"], spin_n=N_SPIN_CELL,
    )
    return {f"S_{k}": float(v) for k, v in zip(keys, vals)}


def run_complete_calculation(
    L1: int = 4,
    J1: float = 1.0,
    J2: float = 0.4,
    Jh: float = 1.0,
    S: float = 0.5,
    mode: str = "zero_temp",
    beta: float = 100.0,
    ansatz: str = "auto",
    mixing: float = 0.5,
    anderson_m: int = 5,
    tol: float = 1e-7,
    max_iter: int = 200,
    verbose: bool = True,
    device: str = "auto",
    save_bond_plot: bool = False,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> dict:
    """运行单点 27-site 3J kagome Schwinger Boson 鞍点计算。"""
    set_device_config(device)

    bond_tab, n_spin, n_bond = create_bond_table_file(
        unit_vector_filepath="unit_vector.in",
        cellspin_filepath="cellspin.in",
        verbose=verbose,
    )
    bond_tab = convert_bond_table_to_jax_array(bond_tab)
    dim, _ = read_unit_vectors("unit_vector.in")
    _, _, spin_positions = read_spin_in_cell(dim=dim, filepath="cellspin.in")

    if save_bond_plot:
        os.makedirs("results", exist_ok=True)
        plot_point_bond_check(save_path="results/kagome27_bonds_check.png")
        if verbose:
            print("已保存 27-site 晶格与键型检查图: results/kagome27_bonds_check.png")

    k1, k2 = build_supercell_k_mesh(L1, L1)
    n_cells = len(k1)
    n_sites_total = n_spin * n_cells

    if verbose:
        print("=" * 65)
        print("27-Site 3J Kagome 反铁磁体 Schwinger Boson 鞍点计算 (DM = 0)")
        print("=" * 65)
        print(f"  模型耦合: J1={J1:g}, J2={J2:g}, Jh={Jh:g}, S={S:g}, DM=0")
        print(f"  超胞网格: {L1}×{L1} 个 27-site 磁原胞 (总自旋数 N_s = {n_sites_total})")
        print(f"  计算模式: {mode}" + (f" (beta={beta:g}, T={1.0/beta:.4f})" if mode == "finite_temp" else " (T=0)"))
        print(f"  初值方案: {ansatz}, mixing={mixing:g}, Anderson m={anderson_m}")

    t0 = time.time()
    res = optimize_saddle_point(
        k1=k1, k2=k2,
        J1=J1, J2=J2, Jh=Jh, S=S,
        bond_tab=bond_tab, spin_n=n_spin,
        mode=mode, beta=beta, ansatz=ansatz,
        mixing=mixing, anderson_m=anderson_m,
        tol=tol, max_iter=max_iter, verbose=verbose,
    )
    elapsed = time.time() - t0

    ssf_diag = _compute_characteristic_ssf(res, k1, k2, bond_tab, spin_positions)
    res.update(ssf_diag)

    if energy_1overN and mode != "finite_temp":
        t1n = time.time()
        e1_info = compute_1overN_energy_correction(
            res["A"], res["B"], res["lam"], J1, J2, Jh, k1, k2, bond_tab, n_quad=n_quad, spin_n=n_spin
        )
        res.update(e1_info)
        ssf_diag.update({
            "eps1_216_raw": e1_info["eps1_216_raw"],
            "eps1_216_reg": e1_info["eps1_216_reg"],
            "energy_total_1overN": e1_info["energy_total_1overN"],
        })
        if verbose:
            print(
                f"  1/N 216-键模涨落能 (n_quad={n_quad}, {time.time()-t1n:.1f}s): "
                f"eps1_reg = {e1_info['eps1_216_reg']:+.6f}  ->  E_tot(SP+1/N) = {e1_info['energy_total_1overN']:.6f}"
            )

    if verbose:
        print("\n" + "=" * 65)
        print(f"鞍点优化汇总 (耗时: {elapsed:.2f}s, 收敛={res['converged']}, ansatz={res['ansatz']})")
        print(f"  能量/格点 E/N          = {res['energy_per_site']:.6f}")
        print(f"  最小自旋子能隙 Δ_min    = {res['spinon_gap']:.6f} (k_idx={res['k_min_idx']})")
        print(f"  凝聚密度 n_c           = {res['condensate_density']:.6f}")
        print(f"  局域化学势 <λ_H>, <λ_B> = {res['lam_H_mean']:.5f}, {res['lam_B_mean']:.5f}")
        print(f"  最大残差 (field, dens) = ({res['field_err']:.2e}, {res['density_err']:.2e})")
        for t_name in ("J1", "J2", "Jh"):
            st = res["bond_stats"][t_name]
            print(f"  键 {t_name}: <|A|>={st['abs_A_mean']:.4f}, <|B|>={st['abs_B_mean']:.4f}, <S·S>={st['SiSj_mean']:.4f}")
        print(
            f"  静态结构因子: S(K1)={res['S_K1']:.4f}, S(K2)={res['S_K2']:.4f}, "
            f"S(M1)={res['S_M1']:.4f}, S(M2)={res['S_M2']:.4f}, S(Q13)={res['S_Q13']:.4f}"
        )
        print("=" * 65)

    out_path = default_saddle_point_filename(L1, J1, J2, Jh, mode, beta, S=S)
    write_results_to_file(
        out_path,
        A=res["A"], B=res["B"], lam=res["lam"],
        J1=J1, J2=J2, Jh=Jh, S=S, L1=L1,
        mode=mode, beta=beta, ansatz=res["ansatz"],
        energy_per_site=res["energy_per_site"],
        spinon_gap=res["spinon_gap"],
        condensate_density=res["condensate_density"],
        metadata=ssf_diag,
    )
    return res


def run_j2_phase_scan(
    J2_list: List[float],
    L1: int = 3,
    J1: float = 1.0,
    Jh: float = 1.0,
    S: float = 0.5,
    mode: str = "zero_temp",
    beta: float = 100.0,
    ansatz: str = "auto",
    mixing: float = 0.5,
    anderson_m: int = 5,
    tol: float = 1e-6,
    max_iter: int = 150,
    device: str = "auto",
    verbose: bool = True,
) -> dict:
    """固定 J1、Jh，沿 J2 扫描捕捉 (1/3, 1/3) 磁有序进入无序相的演化特征。"""
    set_device_config(device)
    bond_tab, n_spin, _ = create_bond_table_file(verbose=False)
    bond_tab = convert_bond_table_to_jax_array(bond_tab)
    dim, _ = read_unit_vectors("unit_vector.in")
    _, _, spin_positions = read_spin_in_cell(dim=dim, filepath="cellspin.in")
    k1, k2 = build_supercell_k_mesh(L1, L1)

    records = {
        "J2": [], "energy_per_site": [], "spinon_gap": [], "condensate_density": [],
        "lam_H_mean": [], "lam_B_mean": [], "S_K1": [], "S_K2": [], "S_M1": [], "S_M2": [],
        "ansatz": [],
    }

    print("=" * 88)
    print(f"27-Site 3J Kagome 参数扫描: J1={J1:g}, Jh={Jh:g}, S={S:g}, L1={L1} (N_s={27*L1*L1}), ansatz={ansatz}")
    print("=" * 88)

    for J2 in J2_list:
        res = optimize_saddle_point(
            k1=k1, k2=k2, J1=J1, J2=J2, Jh=Jh, S=S,
            bond_tab=bond_tab, spin_n=n_spin, mode=mode, beta=beta,
            ansatz=ansatz, mixing=mixing, anderson_m=anderson_m,
            tol=tol, max_iter=max_iter, verbose=False, log_path=None,
        )
        ssf = _compute_characteristic_ssf(res, k1, k2, bond_tab, spin_positions)
        out_path = default_saddle_point_filename(L1, J1, J2, Jh, mode, beta, S=S)
        write_results_to_file(
            out_path,
            A=res["A"], B=res["B"], lam=res["lam"],
            J1=J1, J2=J2, Jh=Jh, S=S, L1=L1,
            mode=mode, beta=beta, ansatz=res["ansatz"],
            energy_per_site=res["energy_per_site"],
            spinon_gap=res["spinon_gap"],
            condensate_density=res["condensate_density"],
            metadata=ssf,
        )

        records["J2"].append(J2)
        records["energy_per_site"].append(res["energy_per_site"])
        records["spinon_gap"].append(res["spinon_gap"])
        records["condensate_density"].append(res["condensate_density"])
        records["lam_H_mean"].append(res["lam_H_mean"])
        records["lam_B_mean"].append(res["lam_B_mean"])
        records["ansatz"].append(res["ansatz"])
        for key in ("S_K1", "S_K2", "S_M1", "S_M2"):
            records[key].append(ssf[key])

        if verbose:
            print(
                f"  J2={J2:5.2f} [{res['ansatz']:7s}] | E/N={res['energy_per_site']:8.5f} | "
                f"gap={res['spinon_gap']:.5f} | nc={res['condensate_density']:.4f} | "
                f"S(K1)={ssf['S_K1']:.3f} S(K2)={ssf['S_K2']:.3f} S(M1)={ssf['S_M1']:.3f} S(M2)={ssf['S_M2']:.3f}",
                flush=True,
            )

    scan_np = {k: np.asarray(v) for k, v in records.items()}
    os.makedirs("results", exist_ok=True)
    scan_npz = f"results/phase_scan_J1{J1:g}_Jh{Jh:g}_S{S:g}_L{L1}.npz"
    scan_png = f"results/phase_scan_J1{J1:g}_Jh{Jh:g}_S{S:g}_L{L1}.png"
    np.savez(scan_npz, J1=J1, Jh=Jh, S=S, L1=L1, **scan_np)
    plot_phase_transition_scan(
        scan_np, x_key="J2",
        title=f"27-Site 3J Kagome Phase Scan (J1={J1:g}, Jh={Jh:g}, S={S:g}, L={L1})",
        save_path=scan_png,
    )
    print(f"\n扫描结果已保存: {scan_npz} 及图像 {scan_png}")
    return scan_np


def main():
    parser = argparse.ArgumentParser(description="27-Site 3J Kagome SWB 鞍点与相变计算 (DM = 0)")
    parser.add_argument("--L1", type=int, default=4, help="27-site 超胞线性尺寸 (总自旋数 27*L1^2, 默认: 4)")
    parser.add_argument("--J1", type=float, default=1.0, help="耦合 J1 (默认: 1.0)")
    parser.add_argument("--J2", type=float, default=0.4, help="耦合 J2 (默认: 0.4, 对应 kagome_test_DM_06.jl aa=0.4)")
    parser.add_argument("--Jh", type=float, default=1.0, help="六角环耦合 J_hex (默认: 1.0)")
    parser.add_argument("--S", type=float, default=0.5, help="自旋大小 S (默认: 0.5)")
    parser.add_argument("--mode", type=str, default="zero_temp", choices=VALID_MODES, help="计算模式")
    parser.add_argument("--beta", type=float, default=100.0, help="逆温度 β=1/T (仅 finite_temp 模式生效)")
    parser.add_argument("--ansatz", type=str, default="auto", choices=VALID_ANSATZE,
                        help="初值方案: auto(自动比较 order13 与 q0), order13, q0, sqrt3")
    parser.add_argument("--mixing", type=float, default=0.5, help="外层阻尼混合系数 (默认: 0.5)")
    parser.add_argument("--anderson", type=int, default=5, help="Anderson 加速历史深度 (0 为纯 Picard, 默认: 5)")
    parser.add_argument("--tol", type=float, default=1e-7, help="外层键场收敛容差 (默认: 1e-7)")
    parser.add_argument("--max_iter", type=int, default=200, help="外层最大迭代步数 (默认: 200)")
    parser.add_argument("--scan_J2", type=str, default="", help="可选 J2 扫描列表, 如 '0.2,0.4,0.6,0.8,0.9,1.0' 或 '0.1:1.0:10'")
    parser.add_argument("--save_bond_plot", action="store_true", help="保存 27-site 晶格键型检查图")
    parser.add_argument("--energy_1overN", action="store_true", help="附加计算 216-键模 1/N 高斯涨落基态能量修正")
    parser.add_argument("--n_quad", type=int, default=24, help="1/N 虚频 Gauss-Legendre 积分点数 (默认: 24)")
    parser.add_argument("--load", type=str, default="", help="读取并打印已保存的鞍点 .npz/.dat 文件")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "cpu"], help="计算设备")
    parser.add_argument("--quiet", action="store_true", help="安静模式")

    args = parser.parse_args()

    if args.load:
        data = read_results_from_file(args.load)
        print(f"已加载鞍点文件: {args.load}")
        for key in ("J1", "J2", "Jh", "S", "L1", "mode", "beta", "ansatz",
                    "energy_per_site", "spinon_gap", "condensate_density",
                    "S_K1", "S_K2", "S_M1", "S_M2"):
            if key in data:
                print(f"  {key} = {data[key]}")
        return

    if args.scan_J2:
        j2_vals = _parse_scan_values(args.scan_J2)
        run_j2_phase_scan(
            J2_list=j2_vals, L1=args.L1, J1=args.J1, Jh=args.Jh, S=args.S,
            mode=args.mode, beta=args.beta, ansatz=args.ansatz,
            mixing=args.mixing, anderson_m=args.anderson,
            tol=args.tol, max_iter=args.max_iter,
            device=args.device, verbose=not args.quiet,
        )
        return

    run_complete_calculation(
        L1=args.L1, J1=args.J1, J2=args.J2, Jh=args.Jh, S=args.S,
        mode=args.mode, beta=args.beta, ansatz=args.ansatz,
        mixing=args.mixing, anderson_m=args.anderson,
        tol=args.tol, max_iter=args.max_iter,
        verbose=not args.quiet, device=args.device,
        save_bond_plot=args.save_bond_plot,
        energy_1overN=args.energy_1overN,
        n_quad=args.n_quad,
    )


if __name__ == "__main__":
    main()
