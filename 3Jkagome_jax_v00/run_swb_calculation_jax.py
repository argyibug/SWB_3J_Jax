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

  # 5. 固定 J2/Jh 扫描 J1, 输出 E/N、能隙、凝聚密度与 S(K)/S(M) 演化
  python run_swb_calculation_jax.py --L1 3 --J2 0.4 --Jh 1.0 --scan_J1 0.4,0.6,0.8,1.0

  # 6. J1 x J2 二维网格扫描 (Cartesian product), 输出 9 个物理量的 2D 热图
  python run_swb_calculation_jax.py --L1 3 --scan_J1 0.6,0.8,1.0 --scan_J2 0.2,0.4,0.6,0.8

  # 7. MPI 并行扫描 (例如 10 个 CPU 进程): 各 rank 按静态轮询步长分摊参数点并写各自的鞍点文件,
  #    rank 0 汇总 phase_scan*.npz/.png 及 ansatz_candidates_*.npz。支持 1D 和 2D 扫描。
  mpiexec -n 10 python run_swb_calculation_jax.py --L1 4 --scan_J2 0.2,0.4,0.6,0.8,0.9,1.0
  mpiexec -n 10 python run_swb_calculation_jax.py --L1 4 --scan_J1 0.6,0.8,1.0 --scan_J2 0.2,0.4,0.6,0.8
"""

import argparse
import os
import time
from typing import List, Optional

# --- 可选 MPI 支持: 必须在导入 numpy/jax 之前初始化并限制每 rank 线程数 ---
try:
    from mpi4py import MPI
    _MPI_COMM = MPI.COMM_WORLD
    _MPI_RANK = _MPI_COMM.Get_rank()
    _MPI_SIZE = _MPI_COMM.Get_size()
except Exception:
    MPI = None
    _MPI_COMM = None
    _MPI_RANK = 0
    _MPI_SIZE = 1

if _MPI_SIZE > 1:
    for _thread_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(_thread_var, "1")
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    )

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from IO import (
    N_SPIN_CELL,
    BOND_TYPE_NAMES,
    create_bond_table_file,
    convert_bond_table_to_jax_array,
    read_bond_table,
    set_global_params,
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
from saddle_point_optimization_jax import (
    optimize_saddle_point,
    VALID_MODES,
    VALID_ANSATZE,
    AUTO_CANDIDATE_ANSATZE,
)
from spectral_calculation_jax import calculate_static_ssf_jax
from fluctuation_1overN_jax import compute_1overN_energy_correction
from visualization import plot_phase_transition_scan, plot_phase_transition_scan_2d


def set_device_config(device_type: str = "auto"):
    """设置 JAX 计算设备。"""
    mpi_active = _MPI_SIZE > 1 and _MPI_COMM is not None
    if mpi_active and device_type == "auto":
        # 多进程扫描时默认每 rank 使用 CPU 单进程, 避免争抢 GPU/线程。
        device_type = "cpu"
    if device_type == "cpu":
        jax.config.update("jax_platform_name", "cpu")
        if _MPI_RANK == 0:
            if mpi_active:
                print(f"强制使用 CPU 进行计算 (MPI ranks={_MPI_SIZE})")
            else:
                print("强制使用 CPU 进行计算")
    elif device_type == "gpu":
        try:
            gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
            if gpu_devices:
                jax.config.update("jax_platform_name", "gpu")
                if _MPI_RANK == 0:
                    print("强制使用 GPU 进行计算")
            else:
                if _MPI_RANK == 0:
                    print("GPU 不可用，自动回退到 CPU")
                jax.config.update("jax_platform_name", "cpu")
        except Exception:
            jax.config.update("jax_platform_name", "cpu")
    if _MPI_RANK == 0:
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


def _mpi_active() -> bool:
    return _MPI_SIZE > 1 and _MPI_COMM is not None


def _mpi_prefix() -> str:
    return f"[rank {_MPI_RANK}/{_MPI_SIZE}] " if _mpi_active() else ""


def _prepare_scan_bond_table():
    """在 MPI 下只让 rank 0 写 bond.log, 其余 rank barrier 后读取, 避免并发写冲突。"""
    if _mpi_active():
        if _MPI_RANK == 0:
            bond_tab, n_spin, _ = create_bond_table_file(verbose=False)
        _MPI_COMM.Barrier()
        if _MPI_RANK != 0:
            dim, unit_vectors = read_unit_vectors("unit_vector.in")
            _, n_spin, spin_positions = read_spin_in_cell(dim=dim, filepath="cellspin.in")
            bond_tab, n_spin, n_bond = read_bond_table("bond.log")
            set_global_params(
                bond_tab=bond_tab,
                bond_n=n_bond,
                spin_n=n_spin,
                unit_vectors=unit_vectors,
                spin_positions=spin_positions,
            )
        bond_tab = convert_bond_table_to_jax_array(bond_tab)
        return bond_tab, n_spin
    bond_tab, n_spin, _ = create_bond_table_file(verbose=False)
    bond_tab = convert_bond_table_to_jax_array(bond_tab)
    return bond_tab, n_spin


_SCAN_SCALAR_KEYS = (
    "energy_per_site", "spinon_gap", "condensate_density",
    "lam_H_mean", "lam_B_mean", "S_K1", "S_K2", "S_M1", "S_M2",
    "field_err", "density_err",
)
_SCAN_1OVERN_KEYS = (
    "eps1_216_raw", "eps1_216_reg", "energy_total_1overN",
)


def _try_load_resumed_point(
    out_path: str,
    L1: int,
    mode: str,
    beta: float,
    ansatz: str,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> Optional[tuple]:
    """若已有有效单点鞍点文件，读取并组装扫描记录以支持断点续算。

    返回 ``(rec, saved, needs_1overN)``；若文件不存在或不满足复用条件则返回 ``None``。
    当 ``energy_1overN=True`` 且旧文件已收敛但尚未计算 1/N 修正时，返回
    ``needs_1overN=True``，由调用方直接复用旧鞍点 (A, B, lam) 补算 1/N 修正。
    """
    if not os.path.isfile(out_path):
        return None
    try:
        saved = read_results_from_file(out_path)
    except Exception:
        return None
    required = (
        "A", "B", "lam", "energy_per_site", "spinon_gap", "condensate_density",
        "ansatz", "S_K1", "S_K2", "S_M1", "S_M2",
    )
    if any(k not in saved for k in required):
        return None
    if int(saved.get("L1", -1)) != int(L1) or str(saved.get("mode", "")) != str(mode):
        return None
    if mode == "finite_temp" and not np.isclose(float(saved.get("beta", np.nan)), float(beta), rtol=1e-9, atol=1e-12):
        return None
    saved_ansatz = str(saved["ansatz"])
    if ansatz != "auto" and saved_ansatz != ansatz:
        return None
    if "converged" in saved and not bool(saved["converged"]):
        return None
    lam = np.asarray(saved["lam"], dtype=np.float64)
    if lam.size < N_SPIN_CELL:
        return None
    rec = {
        "energy_per_site": float(saved["energy_per_site"]),
        "spinon_gap": float(saved["spinon_gap"]),
        "condensate_density": float(saved["condensate_density"]),
        "lam_H_mean": float(np.mean(lam[:18])),
        "lam_B_mean": float(np.mean(lam[18:])),
        "S_K1": float(saved["S_K1"]),
        "S_K2": float(saved["S_K2"]),
        "S_M1": float(saved["S_M1"]),
        "S_M2": float(saved["S_M2"]),
        "field_err": float(saved.get("field_err", np.nan)),
        "density_err": float(saved.get("density_err", np.nan)),
        "converged": bool(saved.get("converged", True)),
        "n_iter": int(saved.get("n_iter", -1)),
        "ansatz": saved_ansatz,
        "elapsed": 0.0,
        "reused": True,
        "candidate_summary": None,
    }
    for k in ("energy_per_site", "spinon_gap", "condensate_density", "S_K1", "S_K2", "S_M1", "S_M2"):
        if not np.isfinite(rec[k]):
            return None

    needs_1overN = False
    if energy_1overN and mode != "finite_temp":
        has_all_1n = all(
            k in saved and np.isfinite(float(saved[k])) for k in _SCAN_1OVERN_KEYS
        )
        saved_nq = int(saved["n_quad"]) if "n_quad" in saved else None
        if has_all_1n and (saved_nq is None or saved_nq == int(n_quad)):
            for k in _SCAN_1OVERN_KEYS:
                rec[k] = float(saved[k])
        else:
            needs_1overN = True
    return rec, saved, needs_1overN


def _compute_scan_point(
    L1: int, J1: float, J2: float, Jh: float, S: float,
    mode: str, beta: float, ansatz: str, mixing: float, anderson_m: int,
    tol: float, max_iter: int,
    k1: np.ndarray, k2: np.ndarray, bond_tab: np.ndarray, n_spin: int,
    spin_positions: np.ndarray,
    resume: bool = False,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> dict:
    """求解单个扫描点并写出该点的标准鞍点文件, 返回可 MPI gather 的标量记录。"""
    do_1overN = bool(energy_1overN and mode != "finite_temp")
    out_path = default_saddle_point_filename(L1, float(J1), float(J2), Jh, mode, beta, S=S)
    if resume:
        loaded = _try_load_resumed_point(
            out_path, L1=L1, mode=mode, beta=beta, ansatz=ansatz,
            energy_1overN=do_1overN, n_quad=n_quad,
        )
        if loaded is not None:
            rec, saved, needs_1overN = loaded
            if not needs_1overN:
                return rec
            # 复用已有收敛鞍点 (A, B, lam)，仅补算 216 键模 1/N 高斯涨落能并回写单点文件
            t_pt = time.time()
            e1_info = compute_1overN_energy_correction(
                saved["A"], saved["B"], saved["lam"],
                float(J1), float(J2), Jh, k1, k2, bond_tab,
                n_quad=n_quad, spin_n=n_spin,
            )
            meta = {
                k: saved[k]
                for k in ("S_K1", "S_K2", "S_M1", "S_M2", "S_Q13",
                          "converged", "field_err", "density_err", "n_iter")
                if k in saved
            }
            meta.update({
                "eps1_216_raw": float(e1_info["eps1_216_raw"]),
                "eps1_216_reg": float(e1_info["eps1_216_reg"]),
                "energy_total_1overN": float(e1_info["energy_total_1overN"]),
                "n_quad": int(n_quad),
            })
            write_results_to_file(
                out_path,
                A=saved["A"], B=saved["B"], lam=saved["lam"],
                J1=float(J1), J2=float(J2), Jh=Jh, S=S, L1=L1,
                mode=mode, beta=beta, ansatz=rec["ansatz"],
                energy_per_site=rec["energy_per_site"],
                spinon_gap=rec["spinon_gap"],
                condensate_density=rec["condensate_density"],
                metadata=meta,
                verbose=(_MPI_RANK == 0) if _mpi_active() else True,
            )
            rec["eps1_216_raw"] = float(e1_info["eps1_216_raw"])
            rec["eps1_216_reg"] = float(e1_info["eps1_216_reg"])
            rec["energy_total_1overN"] = float(e1_info["energy_total_1overN"])
            rec["elapsed"] = time.time() - t_pt
            return rec

    t_pt = time.time()
    res = optimize_saddle_point(
        k1=k1, k2=k2, J1=float(J1), J2=float(J2), Jh=Jh, S=S,
        bond_tab=bond_tab, spin_n=n_spin, mode=mode, beta=beta,
        ansatz=ansatz, mixing=mixing, anderson_m=anderson_m,
        tol=tol, max_iter=max_iter, verbose=False, log_path=None,
    )
    ssf = _compute_characteristic_ssf(res, k1, k2, bond_tab, spin_positions)
    meta = dict(ssf)
    meta.update({
        "converged": bool(res["converged"]),
        "field_err": float(res["field_err"]),
        "density_err": float(res["density_err"]),
        "n_iter": int(res["n_iter"]),
    })
    e1_info = None
    if do_1overN:
        e1_info = compute_1overN_energy_correction(
            res["A"], res["B"], res["lam"],
            float(J1), float(J2), Jh, k1, k2, bond_tab,
            n_quad=n_quad, spin_n=n_spin,
        )
        meta.update({
            "eps1_216_raw": float(e1_info["eps1_216_raw"]),
            "eps1_216_reg": float(e1_info["eps1_216_reg"]),
            "energy_total_1overN": float(e1_info["energy_total_1overN"]),
            "n_quad": int(n_quad),
        })
    write_results_to_file(
        out_path,
        A=res["A"], B=res["B"], lam=res["lam"],
        J1=float(J1), J2=float(J2), Jh=Jh, S=S, L1=L1,
        mode=mode, beta=beta, ansatz=res["ansatz"],
        energy_per_site=res["energy_per_site"],
        spinon_gap=res["spinon_gap"],
        condensate_density=res["condensate_density"],
        metadata=meta,
        verbose=(_MPI_RANK == 0) if _mpi_active() else True,
    )
    rec = {
        "energy_per_site": float(res["energy_per_site"]),
        "spinon_gap": float(res["spinon_gap"]),
        "condensate_density": float(res["condensate_density"]),
        "lam_H_mean": float(res["lam_H_mean"]),
        "lam_B_mean": float(res["lam_B_mean"]),
        "S_K1": float(ssf["S_K1"]),
        "S_K2": float(ssf["S_K2"]),
        "S_M1": float(ssf["S_M1"]),
        "S_M2": float(ssf["S_M2"]),
        "field_err": float(res["field_err"]),
        "density_err": float(res["density_err"]),
        "converged": bool(res["converged"]),
        "n_iter": int(res["n_iter"]),
        "ansatz": str(res["ansatz"]),
        "elapsed": time.time() - t_pt,
        "reused": False,
        "candidate_summary": res.get("candidate_summary"),
    }
    if e1_info is not None:
        rec["eps1_216_raw"] = float(e1_info["eps1_216_raw"])
        rec["eps1_216_reg"] = float(e1_info["eps1_216_reg"])
        rec["energy_total_1overN"] = float(e1_info["energy_total_1overN"])
    return rec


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
            "n_quad": int(n_quad),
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

    ssf_diag.update({
        "converged": bool(res["converged"]),
        "field_err": float(res["field_err"]),
        "density_err": float(res["density_err"]),
        "n_iter": int(res["n_iter"]),
    })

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


_SCAN_PARAMS = ("J1", "J2")


def run_phase_scan(
    scan_param: str,
    scan_values: List[float],
    L1: int = 3,
    J1: float = 1.0,
    J2: float = 0.4,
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
    resume: bool = False,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> dict:
    """固定其余耦合，沿 J1 或 J2 扫描，汇总 E/N、能隙、凝聚密度与特征 S(q) 并绘图。

    `scan_param` 指定被扫描的耦合，另一耦合取 `J1`/`J2` 中的固定值；输出命名为
    `results/phase_scan_<固定耦合><值>_Jh<...>_S<...>_L<L1>[_beta<...>].npz/.png`，
    每个扫描点另存一份标准鞍点 `.npz`（供 `run_spectra_calculation_jax.py` 直接使用）。
    若 `energy_1overN=True`（零温模式），在每个格点的选定鞍点上附加计算 216 键模 1/N 能量修正。
    """
    if scan_param not in _SCAN_PARAMS:
        raise ValueError(f"scan_param 必须是 {_SCAN_PARAMS} 之一，收到 '{scan_param}'")
    do_1overN = bool(energy_1overN and mode != "finite_temp")
    if energy_1overN and mode == "finite_temp" and _MPI_RANK == 0:
        print("提示: --energy_1overN 仅支持零温模式 (zero_temp)，finite_temp 模式下已跳过。")
    set_device_config(device)
    bond_tab, n_spin = _prepare_scan_bond_table()
    dim, _ = read_unit_vectors("unit_vector.in")
    _, _, spin_positions = read_spin_in_cell(dim=dim, filepath="cellspin.in")
    k1, k2 = build_supercell_k_mesh(L1, L1)

    fixed = {"J1": J1, "J2": J2}
    other_param = "J2" if scan_param == "J1" else "J1"
    other_value = fixed[other_param]
    n_points = len(scan_values)
    if n_points == 0:
        raise ValueError("扫描列表不能为空")

    if _MPI_RANK == 0:
        print("=" * 88)
        mpi_note = f", MPI ranks={_MPI_SIZE}" if _mpi_active() else ""
        resume_note = ", resume=True" if resume else ""
        e1n_note = f", 1/N(n_quad={n_quad})" if do_1overN else ""
        print(
            f"27-Site 3J Kagome 参数扫描: 扫描 {scan_param}, 固定 {other_param}={other_value:g}, "
            f"Jh={Jh:g}, S={S:g}, L1={L1} (N_s={27*L1*L1}), ansatz={ansatz}{mpi_note}{resume_note}{e1n_note}"
        )
        print("=" * 88)

    local_results = []
    for idx in range(_MPI_RANK, n_points, _MPI_SIZE):
        value = scan_values[idx]
        params = {"J1": J1, "J2": J2}
        params[scan_param] = value
        rec = _compute_scan_point(
            L1=L1, J1=params["J1"], J2=params["J2"], Jh=Jh, S=S,
            mode=mode, beta=beta, ansatz=ansatz, mixing=mixing,
            anderson_m=anderson_m, tol=tol, max_iter=max_iter,
            k1=k1, k2=k2, bond_tab=bond_tab, n_spin=n_spin,
            spin_positions=spin_positions, resume=resume,
            energy_1overN=do_1overN, n_quad=n_quad,
        )
        local_results.append((idx, rec))

        if verbose:
            tag_extra = " [REUSED]" if rec["reused"] else ("" if rec["converged"] else " [UNCONV]")
            e1n_str = (
                f" | E_1/N={rec['energy_total_1overN']:8.5f} (eps1={rec['eps1_216_reg']:+.5f})"
                if do_1overN and "energy_total_1overN" in rec
                else ""
            )
            print(
                (_mpi_prefix() if _mpi_active() else "  ")
                + f"{scan_param}={value:5.2f} [{rec['ansatz']:7s}] | E/N={rec['energy_per_site']:8.5f}{e1n_str} | "
                f"gap={rec['spinon_gap']:.5f} | nc={rec['condensate_density']:.4f} | "
                f"S(K1)={rec['S_K1']:.3f} S(K2)={rec['S_K2']:.3f} "
                f"S(M1)={rec['S_M1']:.3f} S(M2)={rec['S_M2']:.3f} ({rec['elapsed']:.1f}s){tag_extra}",
                flush=True,
            )

    if _mpi_active():
        gathered = _MPI_COMM.gather(local_results, root=0)
        if _MPI_RANK != 0:
            _MPI_COMM.Barrier()
            return {}
        all_results = [item for chunk in (gathered or []) for item in (chunk or [])]
        all_results.sort(key=lambda item: item[0])
    else:
        all_results = local_results

    scalar_keys = _SCAN_SCALAR_KEYS + (_SCAN_1OVERN_KEYS if do_1overN else ())
    records = {
        scan_param: [],
        **{key: [] for key in scalar_keys},
        "converged": [],
        "n_iter": [],
        "ansatz": [],
    }
    n_reused = 0
    for idx, rec in all_results:
        records[scan_param].append(scan_values[idx])
        for key in scalar_keys:
            records[key].append(rec.get(key, np.nan))
        records["converged"].append(bool(rec["converged"]))
        records["n_iter"].append(int(rec["n_iter"]))
        records["ansatz"].append(rec["ansatz"])
        if rec.get("reused"):
            n_reused += 1

    scan_np = {
        k: (
            np.asarray(v, dtype=bool) if k == "converged"
            else np.asarray(v, dtype=np.int64) if k == "n_iter"
            else np.asarray(v)
        )
        for k, v in records.items()
    }
    os.makedirs("results", exist_ok=True)
    scan_tag = f"{other_param}{other_value:g}_Jh{Jh:g}_S{S:g}_L{L1}"
    if mode == "finite_temp":
        scan_tag += f"_beta{beta:g}"
    scan_npz = f"results/phase_scan_{scan_tag}.npz"
    scan_png = f"results/phase_scan_{scan_tag}.png"
    extra_meta = {"n_quad": int(n_quad)} if do_1overN else {}
    np.savez(
        scan_npz,
        **{other_param: other_value},
        Jh=Jh, S=S, L1=L1, mode=mode, beta=beta,
        **extra_meta,
        **scan_np,
    )
    plot_phase_transition_scan(
        scan_np, x_key=scan_param,
        title=f"27-Site 3J Kagome Phase Scan ({other_param}={other_value:g}, Jh={Jh:g}, S={S:g}, L={L1})",
        save_path=scan_png,
    )
    n_unconv = int(np.sum(~scan_np["converged"]))
    reused_msg = f", 复用 {n_reused} 点" if n_reused else ""
    unconv_msg = f", 警告: {n_unconv} 点未收敛" if n_unconv else ""
    print(f"\n扫描结果已保存: {scan_npz} 及图像 {scan_png}{reused_msg}{unconv_msg}")
    if _mpi_active():
        _MPI_COMM.Barrier()
    return scan_np


def run_j1_phase_scan(
    J1_list: List[float],
    L1: int = 3,
    J2: float = 0.4,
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
    resume: bool = False,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> dict:
    """固定 J2、Jh，沿 J1 扫描捕捉有序相进入无序相的演化特征。"""
    return run_phase_scan(
        scan_param="J1", scan_values=J1_list, L1=L1, J1=1.0, J2=J2, Jh=Jh, S=S,
        mode=mode, beta=beta, ansatz=ansatz, mixing=mixing, anderson_m=anderson_m,
        tol=tol, max_iter=max_iter, device=device, verbose=verbose, resume=resume,
        energy_1overN=energy_1overN, n_quad=n_quad,
    )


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
    resume: bool = False,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> dict:
    """固定 J1、Jh，沿 J2 扫描捕捉 (1/3, 1/3) 磁有序进入无序相的演化特征。"""
    return run_phase_scan(
        scan_param="J2", scan_values=J2_list, L1=L1, J1=J1, J2=0.4, Jh=Jh, S=S,
        mode=mode, beta=beta, ansatz=ansatz, mixing=mixing, anderson_m=anderson_m,
        tol=tol, max_iter=max_iter, device=device, verbose=verbose, resume=resume,
        energy_1overN=energy_1overN, n_quad=n_quad,
    )


def _save_ansatz_candidates_2d(
    cand_npz: str,
    J1_arr: np.ndarray,
    J2_arr: np.ndarray,
    all_results: list,
    n2: int,
    tol: float,
    max_iter: int,
    mixing: float,
    anderson_m: int,
    merge_existing: bool = False,
) -> int:
    """将 2D auto 扫描的候选 ansatz 能量与收敛诊断保存为 plot_phase_diagram.py 配套 npz。"""
    cand_names = list(AUTO_CANDIDATE_ANSATZE)
    n_cands = len(cand_names)
    by_coord = {}

    if merge_existing and os.path.isfile(cand_npz):
        try:
            with np.load(cand_npz, allow_pickle=False) as old:
                old_names = [str(x) for x in np.asarray(old["ansatz_order"]).ravel()]
                if old_names == cand_names:
                    o_j1 = np.asarray(old["J1"], dtype=np.float64).ravel()
                    o_j2 = np.asarray(old["J2"], dtype=np.float64).ravel()
                    o_e = np.asarray(old["energy_per_site"], dtype=np.float64)
                    o_fe = np.asarray(old["field_err"], dtype=np.float64) if "field_err" in old else np.full_like(o_e, np.nan)
                    o_de = np.asarray(old["density_err"], dtype=np.float64) if "density_err" in old else np.full_like(o_e, np.nan)
                    o_cv = np.asarray(old["converged"], dtype=bool) if "converged" in old else np.zeros(o_e.shape, dtype=bool)
                    o_ni = np.asarray(old["n_iter"], dtype=np.int64) if "n_iter" in old else np.full(o_e.shape, -1, dtype=np.int64)
                    o_gp = np.asarray(old["spinon_gap"], dtype=np.float64) if "spinon_gap" in old else np.full_like(o_e, np.nan)
                    o_nc = np.asarray(old["condensate_density"], dtype=np.float64) if "condensate_density" in old else np.full_like(o_e, np.nan)
                    for k in range(len(o_j1)):
                        key = (round(float(o_j1[k]), 9), round(float(o_j2[k]), 9))
                        by_coord[key] = (
                            float(o_j1[k]), float(o_j2[k]),
                            o_e[k].copy(), o_fe[k].copy(), o_de[k].copy(),
                            o_cv[k].copy(), o_ni[k].copy(), o_gp[k].copy(), o_nc[k].copy(),
                        )
        except Exception:
            by_coord = {}

    n_new = 0
    for t, rec in all_results:
        summary = rec.get("candidate_summary")
        if not summary:
            continue
        i = t // n2
        j = t % n2
        j1_v = float(J1_arr[i])
        j2_v = float(J2_arr[j])
        e_row = np.full(n_cands, np.nan, dtype=np.float64)
        fe_row = np.full(n_cands, np.nan, dtype=np.float64)
        de_row = np.full(n_cands, np.nan, dtype=np.float64)
        cv_row = np.zeros(n_cands, dtype=bool)
        ni_row = np.full(n_cands, -1, dtype=np.int64)
        gp_row = np.full(n_cands, np.nan, dtype=np.float64)
        nc_row = np.full(n_cands, np.nan, dtype=np.float64)
        for ci, name in enumerate(cand_names):
            info = summary.get(name)
            if info is None:
                continue
            e_row[ci] = float(info["energy_per_site"])
            fe_row[ci] = float(info["field_err"])
            de_row[ci] = float(info["density_err"])
            cv_row[ci] = bool(info["converged"])
            ni_row[ci] = int(info["n_iter"])
            gp_row[ci] = float(info["spinon_gap"])
            nc_row[ci] = float(info["condensate_density"])
        key = (round(j1_v, 9), round(j2_v, 9))
        by_coord[key] = (j1_v, j2_v, e_row, fe_row, de_row, cv_row, ni_row, gp_row, nc_row)
        n_new += 1

    if n_new == 0:
        return 0

    ordered = [by_coord[k] for k in sorted(by_coord.keys())]
    np.savez(
        cand_npz,
        J1=np.asarray([r[0] for r in ordered], dtype=np.float64),
        J2=np.asarray([r[1] for r in ordered], dtype=np.float64),
        ansatz_order=np.asarray(cand_names),
        energy_per_site=np.asarray([r[2] for r in ordered], dtype=np.float64),
        field_err=np.asarray([r[3] for r in ordered], dtype=np.float64),
        density_err=np.asarray([r[4] for r in ordered], dtype=np.float64),
        converged=np.asarray([r[5] for r in ordered], dtype=bool),
        n_iter=np.asarray([r[6] for r in ordered], dtype=np.int64),
        spinon_gap=np.asarray([r[7] for r in ordered], dtype=np.float64),
        condensate_density=np.asarray([r[8] for r in ordered], dtype=np.float64),
        tol=float(tol),
        max_iter=int(max_iter),
        mixing=float(mixing),
        anderson_m=int(anderson_m),
    )
    return len(ordered)


def run_2d_phase_scan(
    J1_list: List[float],
    J2_list: List[float],
    L1: int = 3,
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
    resume: bool = False,
    energy_1overN: bool = False,
    n_quad: int = 24,
) -> dict:
    """在 (J1, J2) 二维网格 (Cartesian product) 上逐点求鞍点并汇总热图数据。

    固定 Jh、S、L1 等参数，对 J1_list x J2_list 的全部 n_J1*n_J2 个组合逐点求解，
    每个点各自保存一份标准鞍点 `.npz/.dat`；同时汇总为形状 (n_J1, n_J2) 的二维
    数组，保存 `results/phase_scan2d_Jh<..>_S<..>_L<..>[_beta<..>].npz/.png`；
    当 `ansatz == "auto"` 时同步输出 `results/ansatz_candidates_<tag>.npz`；
    当 `energy_1overN=True`（零温模式）时，在每个格点的选定鞍点上附加计算
    216 键模 1/N 高斯涨落基态能量修正。
    """
    do_1overN = bool(energy_1overN and mode != "finite_temp")
    if energy_1overN and mode == "finite_temp" and _MPI_RANK == 0:
        print("提示: --energy_1overN 仅支持零温模式 (zero_temp)，finite_temp 模式下已跳过。")
    set_device_config(device)
    bond_tab, n_spin = _prepare_scan_bond_table()
    dim, _ = read_unit_vectors("unit_vector.in")
    _, _, spin_positions = read_spin_in_cell(dim=dim, filepath="cellspin.in")
    k1, k2 = build_supercell_k_mesh(L1, L1)

    J1_arr = np.asarray(J1_list, dtype=np.float64)
    J2_arr = np.asarray(J2_list, dtype=np.float64)
    n1, n2 = len(J1_arr), len(J2_arr)
    if n1 == 0 or n2 == 0:
        raise ValueError("--scan_J1 与 --scan_J2 的扫描列表都不能为空")
    total = n1 * n2

    if _MPI_RANK == 0:
        print("=" * 88)
        mpi_note = f", MPI ranks={_MPI_SIZE}" if _mpi_active() else ""
        resume_note = ", resume=True" if resume else ""
        e1n_note = f", 1/N(n_quad={n_quad})" if do_1overN else ""
        print(
            f"27-Site 3J Kagome 二维参数扫描 (J1 x J2 Cartesian product): "
            f"n_J1={n1}, n_J2={n2}, 共 {total} 点, Jh={Jh:g}, S={S:g}, L1={L1} "
            f"(N_s={27 * L1 * L1}), ansatz={ansatz}{mpi_note}{resume_note}{e1n_note}"
        )
        print("=" * 88)

    local_results = []
    t_scan = time.time()
    for t in range(_MPI_RANK, total, _MPI_SIZE):
        i = t // n2
        j = t % n2
        J1 = float(J1_arr[i])
        J2 = float(J2_arr[j])
        rec = _compute_scan_point(
            L1=L1, J1=J1, J2=J2, Jh=Jh, S=S,
            mode=mode, beta=beta, ansatz=ansatz, mixing=mixing,
            anderson_m=anderson_m, tol=tol, max_iter=max_iter,
            k1=k1, k2=k2, bond_tab=bond_tab, n_spin=n_spin,
            spin_positions=spin_positions, resume=resume,
            energy_1overN=do_1overN, n_quad=n_quad,
        )
        local_results.append((t, rec))
        if verbose:
            tag_extra = " [REUSED]" if rec["reused"] else ("" if rec["converged"] else " [UNCONV]")
            e1n_str = (
                f" | E_1/N={rec['energy_total_1overN']:8.5f} (eps1={rec['eps1_216_reg']:+.5f})"
                if do_1overN and "energy_total_1overN" in rec
                else ""
            )
            print(
                (_mpi_prefix() if _mpi_active() else "  ")
                + f"[{t + 1:3d}/{total}] J1={J1:5.2f}, J2={J2:5.2f} [{rec['ansatz']:7s}] | "
                f"E/N={rec['energy_per_site']:8.5f}{e1n_str} | gap={rec['spinon_gap']:.5f} | "
                f"nc={rec['condensate_density']:.4f} | "
                f"S(K1)={rec['S_K1']:.3f} S(K2)={rec['S_K2']:.3f} "
                f"S(M1)={rec['S_M1']:.3f} S(M2)={rec['S_M2']:.3f} ({rec['elapsed']:.1f}s){tag_extra}",
                flush=True,
            )

    if _mpi_active():
        gathered = _MPI_COMM.gather(local_results, root=0)
        if _MPI_RANK != 0:
            _MPI_COMM.Barrier()
            return {}
        all_results = [item for chunk in (gathered or []) for item in (chunk or [])]
        all_results.sort(key=lambda item: item[0])
    else:
        all_results = local_results

    scalar_keys = _SCAN_SCALAR_KEYS + (_SCAN_1OVERN_KEYS if do_1overN else ())
    grid = {
        key: np.full((n1, n2), np.nan, dtype=np.float64)
        for key in scalar_keys
    }
    converged_grid = np.zeros((n1, n2), dtype=bool)
    n_iter_grid = np.full((n1, n2), -1, dtype=np.int64)
    ansatz_rows = [[""] * n2 for _ in range(n1)]
    n_reused = 0
    for t, rec in all_results:
        i = t // n2
        j = t % n2
        for key in scalar_keys:
            grid[key][i, j] = rec.get(key, np.nan)
        converged_grid[i, j] = bool(rec["converged"])
        n_iter_grid[i, j] = int(rec["n_iter"])
        ansatz_rows[i][j] = rec["ansatz"]
        if rec.get("reused"):
            n_reused += 1

    ansatz_grid = np.asarray(ansatz_rows)
    scan_np = {
        "J1": J1_arr,
        "J2": J2_arr,
        **grid,
        "converged": converged_grid,
        "n_iter": n_iter_grid,
        "ansatz": ansatz_grid,
    }
    os.makedirs("results", exist_ok=True)
    scan_tag = f"Jh{Jh:g}_S{S:g}_L{L1}"
    if mode == "finite_temp":
        scan_tag += f"_beta{beta:g}"
    scan_npz = f"results/phase_scan2d_{scan_tag}.npz"
    scan_png = f"results/phase_scan2d_{scan_tag}.png"
    extra_meta = {"n_quad": int(n_quad)} if do_1overN else {}
    np.savez(scan_npz, Jh=Jh, S=S, L1=L1, mode=mode, beta=beta, **extra_meta, **scan_np)

    cand_msg = ""
    if ansatz == "auto":
        cand_npz = f"results/ansatz_candidates_{scan_tag}.npz"
        n_cand_saved = _save_ansatz_candidates_2d(
            cand_npz, J1_arr, J2_arr, all_results, n2=n2,
            tol=tol, max_iter=max_iter, mixing=mixing, anderson_m=anderson_m,
            merge_existing=resume,
        )
        if n_cand_saved > 0:
            cand_msg = f", 候选能量 {cand_npz} ({n_cand_saved} 点)"

    plot_phase_transition_scan_2d(
        scan_np, x_key="J1", y_key="J2",
        title=(
            f"3J Kagome 2D Phase Scan: J1 x J2 (Jh={Jh:g}, S={S:g}, L={L1}, "
            f"n_J1={n1}, n_J2={n2})"
        ),
        save_path=scan_png,
    )
    n_unconv = int(np.sum(~converged_grid))
    reused_msg = f", 复用 {n_reused} 点" if n_reused else ""
    unconv_msg = f", 警告: {n_unconv} 点未收敛" if n_unconv else ""
    print(
        f"\n二维扫描完成 ({time.time() - t_scan:.1f}s), 共 {len(all_results)} 点{reused_msg}{unconv_msg}; "
        f"结果已保存: {scan_npz} 及图像 {scan_png}{cand_msg}"
    )
    if n_unconv > 0:
        unconv_coords = np.argwhere(~converged_grid)
        preview = ", ".join(
            f"({J1_arr[i]:g}, {J2_arr[j]:g})" for i, j in unconv_coords[:10]
        )
        suffix = f" 等共 {n_unconv} 点" if n_unconv > 10 else ""
        print(f"  未收敛格点示例: {preview}{suffix}")
    if _mpi_active():
        _MPI_COMM.Barrier()
    return scan_np


def main():
    parser = argparse.ArgumentParser(description="27-Site 3J Kagome SWB 鞍点与相变计算 (DM = 0)")
    parser.add_argument("--L1", type=int, default=4, help="27-site 超胞线性尺寸 (总自旋数 27*L1^2, 默认: 4)")
    parser.add_argument("--J1", type=float, default=1.0, help="耦合 J1 (默认: 1.0; 指定 --scan_J1 时该值被扫描列表替换)")
    parser.add_argument("--J2", type=float, default=0.4, help="耦合 J2 (默认: 0.4, 对应 kagome_test_DM_06.jl aa=0.4; 指定 --scan_J2 时该值被扫描列表替换)")
    parser.add_argument("--Jh", type=float, default=1.0, help="六角环耦合 J_hex (默认: 1.0)")
    parser.add_argument("--S", type=float, default=0.5, help="自旋大小 S (默认: 0.5)")
    parser.add_argument("--mode", type=str, default="zero_temp", choices=VALID_MODES, help="计算模式")
    parser.add_argument("--beta", type=float, default=100.0, help="逆温度 β=1/T (仅 finite_temp 模式生效)")
    parser.add_argument("--ansatz", type=str, default="auto", choices=VALID_ANSATZE,
                        help="初值方案: auto(自动比较 order13、q0 与 sqrt3), order13, q0, sqrt3")
    parser.add_argument("--mixing", type=float, default=0.5, help="外层阻尼混合系数 (默认: 0.5)")
    parser.add_argument("--anderson", type=int, default=5, help="Anderson 加速历史深度 (0 为纯 Picard, 默认: 5)")
    parser.add_argument("--tol", type=float, default=1e-7, help="外层键场收敛容差 (默认: 1e-7)")
    parser.add_argument("--max_iter", type=int, default=200, help="外层最大迭代步数 (默认: 200)")
    parser.add_argument("--scan_J1", type=str, default="", help="可选 J1 扫描列表 (如 '0.4,0.6,0.8,1.0' 或 '0.1:1.0:10')；只给 --scan_J1 时固定 --J2；与 --scan_J2 同时给出时做 J1 x J2 二维网格扫描")
    parser.add_argument("--scan_J2", type=str, default="", help="可选 J2 扫描列表 (如 '0.2,0.4,0.6,0.8,0.9,1.0' 或 '0.1:1.0:10')；只给 --scan_J2 时固定 --J1；与 --scan_J1 同时给出时做 J1 x J2 二维网格扫描")
    parser.add_argument("--resume", action="store_true", help="扫描模式下复用已有收敛的单点结果文件，跳过重算")
    parser.add_argument("--save_bond_plot", action="store_true", help="保存 27-site 晶格键型检查图")
    parser.add_argument("--energy_1overN", action="store_true", help="附加计算 216-键模 1/N 高斯涨落基态能量修正 (单点与 1D/2D 零温扫描均支持)")
    parser.add_argument("--n_quad", type=int, default=24, help="1/N 虚频 Gauss-Legendre 积分点数 (默认: 24)")
    parser.add_argument("--load", type=str, default="", help="读取并打印已保存的鞍点 .npz/.dat 文件")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "cpu"], help="计算设备")
    parser.add_argument("--quiet", action="store_true", help="安静模式")

    args = parser.parse_args()

    is_scan = bool(args.scan_J1 or args.scan_J2)
    if _mpi_active() and _MPI_RANK != 0 and (args.load or not is_scan):
        # 单点计算和 --load 不需要多 rank: 由 rank 0 执行, 其余 rank 直接退出。
        return

    if args.load:
        data = read_results_from_file(args.load)
        print(f"已加载鞍点文件: {args.load}")
        for key in ("J1", "J2", "Jh", "S", "L1", "mode", "beta", "ansatz",
                    "energy_per_site", "eps1_216_raw", "eps1_216_reg", "energy_total_1overN",
                    "spinon_gap", "condensate_density",
                    "converged", "field_err", "density_err", "n_iter",
                    "S_K1", "S_K2", "S_M1", "S_M2"):
            if key in data:
                print(f"  {key} = {data[key]}")
        return

    if args.scan_J1 and args.scan_J2:
        j1_vals = _parse_scan_values(args.scan_J1)
        j2_vals = _parse_scan_values(args.scan_J2)
        run_2d_phase_scan(
            J1_list=j1_vals, J2_list=j2_vals, L1=args.L1,
            Jh=args.Jh, S=args.S, mode=args.mode, beta=args.beta, ansatz=args.ansatz,
            mixing=args.mixing, anderson_m=args.anderson,
            tol=args.tol, max_iter=args.max_iter,
            device=args.device, verbose=not args.quiet, resume=args.resume,
            energy_1overN=args.energy_1overN, n_quad=args.n_quad,
        )
        return

    if args.scan_J1:
        j1_vals = _parse_scan_values(args.scan_J1)
        run_j1_phase_scan(
            J1_list=j1_vals, L1=args.L1, J2=args.J2, Jh=args.Jh, S=args.S,
            mode=args.mode, beta=args.beta, ansatz=args.ansatz,
            mixing=args.mixing, anderson_m=args.anderson,
            tol=args.tol, max_iter=args.max_iter,
            device=args.device, verbose=not args.quiet, resume=args.resume,
            energy_1overN=args.energy_1overN, n_quad=args.n_quad,
        )
        return

    if args.scan_J2:
        j2_vals = _parse_scan_values(args.scan_J2)
        run_j2_phase_scan(
            J2_list=j2_vals, L1=args.L1, J1=args.J1, Jh=args.Jh, S=args.S,
            mode=args.mode, beta=args.beta, ansatz=args.ansatz,
            mixing=args.mixing, anderson_m=args.anderson,
            tol=args.tol, max_iter=args.max_iter,
            device=args.device, verbose=not args.quiet, resume=args.resume,
            energy_1overN=args.energy_1overN, n_quad=args.n_quad,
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
