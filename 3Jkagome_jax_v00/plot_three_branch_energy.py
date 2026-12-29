"""
绘制固定 J1 或固定 J2 时，三个初态 ansatz (order13 / q0 / sqrt3) 各自的鞍点能量 E/N。

二维扫描汇总 npz 只保存 winner 的能量；本脚本沿一维参数切片分别从三个初态冷启动
求解鞍点，将每个分支的能量/能隙/凝聚密度/收敛诊断缓存到 results/energy_branches_*.npz
与 .dat（可断点续算），并绘制类似 Fig.5(a) 的三分支能量竞争图。

用法 (需在项目目录 3Jkagome_jax_v00 下运行；每个参数点需解 3 个鞍点，计算较慢):
  # 默认: 固定 J1=1.0, 扫 J2=0.1..1.0 step 0.05
  python plot_three_branch_energy.py

  # 固定 J1=0.5,1.0，画 E/N vs J2（两个面板）
  python plot_three_branch_energy.py --j1 0.5 1.0

  # 固定 J2=0.4，画 E/N vs J1
  python plot_three_branch_energy.py --j2 0.4

  # 自定义扫描范围/步长（例如在 J2=0.75..1.0 加密）
  python plot_three_branch_energy.py --j1 1.0 --range 0.1 1.0 0.01

  # 重算并覆盖缓存
  python plot_three_branch_energy.py --j1 1.0 --range 0.5 0.6 0.05 --force

说明: 缓存文件 results/energy_branches_vs_<sweep>_J<...>_Jh1_S0.5_L4.npz/.dat 保存所有
已计算过的扫描点；再次运行会复用缓存并只补算缺失点。只有 converged 且
density_err < 1e-4 的分支点会被画在能量曲线上。
"""

import argparse
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_swb_calculation_jax import (
    N_SPIN_CELL,
    _prepare_scan_bond_table,
    build_supercell_k_mesh,
    optimize_saddle_point,
    set_device_config,
)


ANSATZ_ORDER = ("order13", "q0", "sqrt3")
DENSITY_ERR_TOL = 1e-4
BRANCH_FIELDS = ("E", "gap", "nc", "field_err", "density_err", "converged", "n_iter")
BRANCH_STYLE = {
    "order13": {"color": "#d62728", "marker": "o", "label": r"$q_{1/3}$ (order13)"},
    "q0": {"color": "#1f77b4", "marker": "s", "label": r"$q=0$ (0-flux)"},
    "sqrt3": {"color": "#2ca02c", "marker": "^", "label": r"$\sqrt{3}\times\sqrt{3}$ ($\pi$-flux)"},
}


def _model_note(args):
    ns = N_SPIN_CELL * int(args.L1) * int(args.L1)
    mode = args.mode if args.mode == "zero_temp" else f"{args.mode}, beta={args.beta:g}"
    return (
        rf"$J_h={args.Jh:g}$, $S={args.S:g}$, $L_1={int(args.L1)}$, "
        rf"$N_s={ns}$, {mode}"
    )


def _mode_tag(args):
    if args.mode == "zero_temp":
        return ""
    return f"_{args.mode}_beta{args.beta:g}"


def _default_cache_paths(fixed_axis, fixed_value, sweep_axis, args):
    stem = (
        f"energy_branches_vs_{sweep_axis}_J{fixed_axis[-1]}{fixed_value:g}"
        f"_Jh{args.Jh:g}_S{args.S:g}_L{int(args.L1)}{_mode_tag(args)}"
    )
    return os.path.join("results", stem + ".npz"), os.path.join("results", stem + ".dat")


def _default_figure_path(fixed_axis, args):
    return os.path.join(
        "results",
        f"energy_branches_{fixed_axis}fixed_Jh{args.Jh:g}_S{args.S:g}"
        f"_L{int(args.L1)}{_mode_tag(args)}.png",
    )


def _compose_output(prefix_or_path, family, both):
    suffix = "_J1fixed" if family == "J1" else "_J2fixed"
    if not both:
        return prefix_or_path
    root, ext = os.path.splitext(prefix_or_path)
    if ext.lower() not in (".png", ".pdf", ".svg", ".jpg", ".jpeg"):
        root, ext = prefix_or_path, ".png"
    return f"{root}{suffix}{ext}"


def _make_meta(args, fixed_axis, sweep_axis, fixed_value):
    return {
        "fixed_axis": str(fixed_axis),
        "sweep_axis": str(sweep_axis),
        "fixed_value": float(fixed_value),
        "Jh": float(args.Jh),
        "S": float(args.S),
        "L1": int(args.L1),
        "mode": str(args.mode),
        "beta": float(args.beta),
        "tol": float(args.tol),
        "max_iter": int(args.max_iter),
        "mixing": float(args.mixing),
        "anderson_m": int(args.anderson_m),
    }


def _meta_mismatch(data, meta):
    bad = []
    for key, val in meta.items():
        if key not in data:
            bad.append(key)
            continue
        got = data[key]
        if isinstance(val, str):
            if str(got) != val:
                bad.append(key)
        elif isinstance(val, (int, np.integer)):
            if int(got) != int(val):
                bad.append(key)
        else:
            if not np.isclose(float(got), float(val), rtol=1e-9, atol=1e-12):
                bad.append(key)
    return bad


def _load_cache(npz_path, meta):
    """读取已有缓存；返回 (rows, mismatch_keys)。mismatch 非空表示参数不一致。"""
    if not os.path.isfile(npz_path):
        return None, []
    with np.load(npz_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    mismatch = _meta_mismatch(data, meta)
    if mismatch:
        return None, mismatch
    sweep_axis = meta["sweep_axis"]
    if "sweep_values" not in data:
        data["sweep_values"] = data[sweep_axis]
    sv = np.asarray(data["sweep_values"], dtype=float)
    rows = {}
    for idx, value in enumerate(sv):
        row = {}
        for ans in ANSATZ_ORDER:
            row[ans] = {}
            for field in BRANCH_FIELDS:
                arr = np.asarray(data[f"{field}_{ans}"])
                raw = arr[idx]
                if field == "converged":
                    row[ans][field] = bool(raw)
                elif field == "n_iter":
                    row[ans][field] = int(raw)
                else:
                    row[ans][field] = float(raw)
        rows[round(float(value), 10)] = row
    return rows, []


def _save_cache(npz_path, dat_path, rows_by_value, meta):
    os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
    sv = np.array(sorted(rows_by_value.keys()), dtype=float)
    out = {
        "sweep_values": sv,
        "J1": sv.copy() if meta["sweep_axis"] == "J1" else np.full_like(sv, meta["fixed_value"]),
        "J2": sv.copy() if meta["sweep_axis"] == "J2" else np.full_like(sv, meta["fixed_value"]),
    }
    for key, val in meta.items():
        out[key] = np.asarray(val)
    for ans in ANSATZ_ORDER:
        for field in BRANCH_FIELDS:
            dtype = bool if field == "converged" else (int if field == "n_iter" else float)
            out[f"{field}_{ans}"] = np.array(
                [rows_by_value[round(float(v), 10)][ans][field] for v in sv], dtype=dtype
            )
    tmp_npz = npz_path + ".tmp.npz"
    np.savez(tmp_npz, **out)
    os.replace(tmp_npz, npz_path)
    _write_dat(dat_path, sorted(rows_by_value.keys()), rows_by_value, meta)


def _write_dat(dat_path, sweep_values, rows_by_value, meta):
    os.makedirs(os.path.dirname(dat_path) or ".", exist_ok=True)
    fixed_axis = meta["fixed_axis"]
    sweep_axis = meta["sweep_axis"]
    j1_desc = f"{meta['fixed_value']:g} (fixed)" if fixed_axis == "J1" else "sweep"
    j2_desc = f"{meta['fixed_value']:g} (fixed)" if fixed_axis == "J2" else "sweep"
    ns = N_SPIN_CELL * int(meta["L1"]) * int(meta["L1"])
    lines = [
        f"# 27-site 3J Kagome MFSWB three-branch saddle-point energy density vs {sweep_axis}",
        f"# Model: J1 = {j1_desc}, J2 = {j2_desc}, Jh = {meta['Jh']:g}, DM = 0.0, "
        f"S = {meta['S']:g}, mode = {meta['mode']}, beta = {meta['beta']:g}, "
        f"L1 = {int(meta['L1'])} (N_s = {ns} sites)",
        "# E/N = (1/27) * sum_{b=0}^{53} J_b (|B_b|^2 - |A_b|^2)",
        "# Branches are cold-started from ansatz: order13, q0, sqrt3",
        f"# valid point = converged & density_err < {DENSITY_ERR_TOL:g} & finite E/N",
        "# Columns:",
        f"#  1: {sweep_axis}/Jh",
        "#  2: E_order13  3: gap_order13  4: nc_order13  5: field_err_order13  6: density_err_order13  7: converged_order13  8: n_iter_order13",
        "#  9: E_q0     10: gap_q0     11: nc_q0     12: field_err_q0     13: density_err_q0     14: converged_q0     15: n_iter_q0",
        "# 16: E_sqrt3  17: gap_sqrt3  18: nc_sqrt3  19: field_err_sqrt3  20: density_err_sqrt3  21: converged_sqrt3  22: n_iter_sqrt3",
    ]
    for value in sweep_values:
        row = rows_by_value[round(float(value), 10)]
        cols = [f"{float(value):8.4f}"]
        for ans in ANSATZ_ORDER:
            br = row[ans]
            cols.extend([
                f"{br['E']:14.8f}",
                f"{br['gap']:12.6f}",
                f"{br['nc']:12.6f}",
                f"{br['field_err']:12.4e}",
                f"{br['density_err']:12.4e}",
                f"{int(bool(br['converged'])):d}",
                f"{int(br['n_iter']):4d}",
            ])
        lines.append(" ".join(cols))
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _sanitize(branch):
    out = dict(branch)
    for field in ("E", "gap", "nc", "field_err", "density_err"):
        if not np.isfinite(out[field]):
            out[field] = np.nan
    if not (np.isfinite(out["E"]) and np.isfinite(out["field_err"]) and np.isfinite(out["density_err"])):
        out["converged"] = False
    return out


def _solve_branch(J1, J2, ansatz, ctx):
    t0 = time.time()
    try:
        res = optimize_saddle_point(
            k1=ctx["k1"], k2=ctx["k2"], J1=float(J1), J2=float(J2),
            Jh=ctx["Jh"], S=ctx["S"], bond_tab=ctx["bond_tab"],
            spin_n=ctx["n_spin"], mode=ctx["mode"], beta=ctx["beta"],
            ansatz=ansatz, mixing=ctx["mixing"], anderson_m=ctx["anderson_m"],
            tol=ctx["tol"], max_iter=ctx["max_iter"], verbose=False, log_path=None,
        )
        branch = {
            "E": float(res["energy_per_site"]),
            "gap": float(res["spinon_gap"]),
            "nc": float(res["condensate_density"]),
            "field_err": float(res["field_err"]),
            "density_err": float(res["density_err"]),
            "converged": bool(res["converged"]),
            "n_iter": int(res["n_iter"]),
        }
    except Exception as exc:  # noqa: BLE001 - 记录失败点并继续其它分支
        print(f"  警告: J1={J1:g}, J2={J2:g}, ansatz={ansatz} 求解异常: {exc}", flush=True)
        branch = {
            "E": np.nan, "gap": np.nan, "nc": np.nan,
            "field_err": np.nan, "density_err": np.nan,
            "converged": False, "n_iter": 0,
        }
    branch = _sanitize(branch)
    return branch, time.time() - t0


def _valid_mask(branch):
    return (
        np.asarray(branch["converged"], dtype=bool)
        & np.isfinite(np.asarray(branch["E"], dtype=float))
        & np.isfinite(np.asarray(branch["density_err"], dtype=float))
        & (np.asarray(branch["density_err"], dtype=float) < DENSITY_ERR_TOL)
    )


def _compute_point(J1, J2, ctx, label):
    row = {}
    for ans in ANSATZ_ORDER:
        branch, dt = _solve_branch(J1, J2, ans, ctx)
        row[ans] = branch
        e_txt = f"{branch['E']:.6f}" if np.isfinite(branch["E"]) else "nan"
        print(
            f"[{label}] {ans:8s} E={e_txt:>10s} gap={branch['gap']:.5f} "
            f"nc={branch['nc']:.4f} err={branch['field_err']:.1e} "
            f"gerr={branch['density_err']:.1e} conv={branch['converged']} "
            f"iter={branch['n_iter']:3d} ({dt:.1f}s)",
            flush=True,
        )
    return row


def _build_sweep_values(spec):
    low, high, step = (float(v) for v in spec)
    if not (np.isfinite(low) and np.isfinite(high) and np.isfinite(step)):
        raise SystemExit("--range 的三个参数必须是有限数")
    if step <= 0:
        raise SystemExit(f"--range 步长必须 > 0，实际为 {step}")
    if high < low:
        raise SystemExit(f"--range 的 HIGH={high} 不能小于 LOW={low}")
    n = int(np.floor((high - low) / step + 1e-9)) + 1
    return np.round(low + step * np.arange(n), 10)


def run_group(fixed_axis, fixed_values, sweep_values, args, ctx, both):
    sweep_axis = "J2" if fixed_axis == "J1" else "J1"
    curves = []
    for fixed_value in fixed_values:
        fixed_value = float(fixed_value)
        meta = _make_meta(args, fixed_axis, sweep_axis, fixed_value)
        npz_path, dat_path = _default_cache_paths(fixed_axis, fixed_value, sweep_axis, args)
        rows = {}
        if os.path.isfile(npz_path):
            loaded, mismatch = _load_cache(npz_path, meta)
            if mismatch:
                if args.force:
                    print(f"提示: 缓存 {npz_path} 元数据不一致 ({", ".join(mismatch)})，--force 将覆盖重算")
                else:
                    raise SystemExit(
                        f"缓存 {npz_path} 的参数与本次不一致 ({", ".join(mismatch)})；"
                        "请更换参数或加 --force 重算覆盖"
                    )
            elif loaded is not None:
                rows = loaded
        computed_any = False
        for sweep_value in sweep_values:
            key = round(float(sweep_value), 10)
            if not args.force and key in rows:
                continue
            if fixed_axis == "J1":
                J1, J2 = fixed_value, float(sweep_value)
            else:
                J1, J2 = float(sweep_value), fixed_value
            label = f"J1={J1:g}, J2={J2:g}"
            print(f"计算 {label} ...", flush=True)
            rows[key] = _compute_point(J1, J2, ctx, label)
            if fixed_axis == "J1":
                rows[key]["J1"] = J1
                rows[key]["J2"] = J2
            computed_any = True
            _save_cache(npz_path, dat_path, rows, meta)
        if computed_any or not os.path.isfile(dat_path):
            _save_cache(npz_path, dat_path, rows, meta)
        print(f"三分支数据缓存: {npz_path} / {dat_path}")

        branches = {}
        for ans in ANSATZ_ORDER:
            branches[ans] = {}
            for field in BRANCH_FIELDS:
                dtype = bool if field == "converged" else (int if field == "n_iter" else float)
                branches[ans][field] = np.array(
                    [rows[round(float(v), 10)][ans][field] for v in sweep_values], dtype=dtype
                )
            n_valid = int(np.count_nonzero(_valid_mask(branches[ans])))
            print(f"  {ans:8s}: {n_valid}/{len(sweep_values)} 个点有效 (已收敛且 density_err<{DENSITY_ERR_TOL:g})")
        curves.append({
            "fixed_value": fixed_value,
            "sweep_values": np.asarray(sweep_values, dtype=float).copy(),
            "branches": branches,
        })

    if args.output:
        out_path = args.output
        if both:
            out_path = _compose_output(out_path, fixed_axis, both)
    else:
        out_path = _default_figure_path(fixed_axis, args)
    plot_three_branch(
        curves, fixed_axis, sweep_axis, _model_note(args), out_path,
        sharey=args.sharey, ylim=args.ylim,
    )
    print(f"三分支能量图已保存: {out_path}")
    return out_path


def plot_three_branch(curves, fixed_axis, sweep_axis, model_note, save_path, sharey=False, ylim=None):
    n = len(curves)
    single = n == 1
    if single:
        fig, ax_single = plt.subplots(1, 1, figsize=(7.6, 5.4))
        axes_flat = [ax_single]
    else:
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows),
            sharey=sharey, squeeze=False,
        )
        axes_flat = list(axes.ravel())
    xlabel = rf"$J_{sweep_axis[-1]} / J_h$"
    for ax, curve in zip(axes_flat, curves):
        x = np.asarray(curve["sweep_values"], dtype=float)
        for ans in ANSATZ_ORDER:
            br = curve["branches"][ans]
            y = np.asarray(br["E"], dtype=float).copy()
            y[~_valid_mask(br)] = np.nan
            style = BRANCH_STYLE[ans]
            ax.plot(
                x, y, color=style["color"], marker=style["marker"],
                ms=4.2, lw=1.4, label=style["label"], zorder=3,
            )
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(r"$E/N$ (per site)", fontsize=11)
        if not single:
            ax.set_title(rf"fixed $J_{fixed_axis[-1]}={curve['fixed_value']:g}$", fontsize=11.5)
        ax.grid(True, alpha=0.3, ls="--", lw=0.6)
        if x.size > 1:
            pad = max(0.01, 0.02 * float(x.max() - x.min()))
            ax.set_xlim(float(x.min()) - pad, float(x.max()) + pad)
        else:
            ax.set_xlim(float(x[0]) - 0.05, float(x[0]) + 0.05)
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])
        ax.tick_params(labelsize=10)
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    if single:
        title = (
            rf"Three-ansatz saddle-point energy (fixed $J_{fixed_axis[-1]}={curves[0]['fixed_value']:g}$)"
            + "\n" + model_note
        )
        fig.suptitle(title, fontsize=12.5)
        axes_flat[0].legend(loc="best", fontsize=9.5, framealpha=0.9)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    else:
        title = f"Three-ansatz saddle-point energy branches (fixed {fixed_axis})\n" + model_note
        fig.suptitle(title, fontsize=12.5)
        handles, labels = axes_flat[0].get_legend_handles_labels()
        nrows = int(np.ceil(n / min(3, n)))
        fig.legend(
            handles, labels, loc="lower center", ncol=len(labels),
            frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02 + 0.03 / nrows),
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def main():
    parser = argparse.ArgumentParser(
        description="计算并绘制固定 J1 或 J2 下 order13/q0/sqrt3 三个初态分支的能量曲线"
    )
    parser.add_argument("--j1", nargs="+", type=float, default=None,
                        help="固定 J1 取值列表（横轴为 J2，画 E/N vs J2）")
    parser.add_argument("--j2", nargs="+", type=float, default=None,
                        help="固定 J2 取值列表（横轴为 J1，画 E/N vs J1）")
    parser.add_argument("--range", nargs=3, type=float, metavar=("LOW", "HIGH", "STEP"),
                        default=(0.1, 1.0, 0.05),
                        help="扫描轴取值范围与步长 (默认: 0.1 1.0 0.05)")
    parser.add_argument("-o", "--output", default="",
                        help="输出 PNG 路径；同时算 J1/J2 两组时视为公共前缀并追加 _J1fixed/_J2fixed")
    parser.add_argument("--force", action="store_true", default=False,
                        help="忽略已有缓存，重新计算（并覆盖缓存）")
    parser.add_argument("--L1", type=int, default=4, help="超胞线性尺寸 (默认 4)")
    parser.add_argument("--Jh", type=float, default=1.0, help="J_hex (默认 1.0)")
    parser.add_argument("--S", type=float, default=0.5, help="自旋 S (默认 0.5)")
    parser.add_argument("--mode", choices=("zero_temp", "finite_temp", "gaussian"),
                        default="zero_temp", help="求解模式 (默认 zero_temp)")
    parser.add_argument("--beta", type=float, default=100.0, help="有限温反温度 beta (默认 100)")
    parser.add_argument("--tol", type=float, default=1e-7, help="外层收敛容差 (默认 1e-7)")
    parser.add_argument("--max-iter", dest="max_iter", type=int, default=200,
                        help="外层最大迭代步数 (默认 200)")
    parser.add_argument("--mixing", type=float, default=0.5, help="混合系数 (默认 0.5)")
    parser.add_argument("--anderson-m", dest="anderson_m", type=int, default=5,
                        help="DIIS 历史深度 (默认 5)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto",
                        help="JAX 设备 (默认 auto)")
    parser.add_argument("--sharey", action="store_true", default=False,
                        help="多面板共用 y 轴范围")
    parser.add_argument("--ylim", nargs=2, type=float, metavar=("LOW", "HIGH"), default=None,
                        help="手动指定 y 轴范围 (E/N)")
    args = parser.parse_args()
    if not os.path.isfile("unit_vector.in") or not os.path.isfile("cellspin.in"):
        raise SystemExit("请在项目目录 3Jkagome_jax_v00 下运行本脚本")

    do_j1 = args.j1 is not None or args.j2 is None
    do_j2 = args.j2 is not None
    both = do_j1 and do_j2
    j1_values = [1.0] if args.j1 is None else list(args.j1)
    j2_values = list(args.j2) if args.j2 is not None else []
    sweep_values = _build_sweep_values(args.range)

    set_device_config(args.device)
    print(f"扫描轴取值 ({len(sweep_values)} 点): {sweep_values[0]:g} .. {sweep_values[-1]:g}", flush=True)
    bond_tab, _ = _prepare_scan_bond_table()
    k1, k2 = build_supercell_k_mesh(int(args.L1), int(args.L1))
    ctx = {
        "bond_tab": bond_tab,
        "n_spin": N_SPIN_CELL,
        "k1": k1,
        "k2": k2,
        "Jh": float(args.Jh),
        "S": float(args.S),
        "mode": str(args.mode),
        "beta": float(args.beta),
        "tol": float(args.tol),
        "max_iter": int(args.max_iter),
        "mixing": float(args.mixing),
        "anderson_m": int(args.anderson_m),
    }
    if do_j1:
        run_group("J1", j1_values, sweep_values, args, ctx, both)
    if do_j2:
        run_group("J2", j2_values, sweep_values, args, ctx, both)


if __name__ == "__main__":
    main()
