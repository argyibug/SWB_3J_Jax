"""
绘制固定 J1 或固定 J2 时，每格点平均能量 E/N 随另一个参数的一维切片图。

数据来自二维网格扫描汇总 npz (默认 results/phase_scan2d_Jh1_S0.5_L4.npz)，
每个切片面板中按 ansatz 相区绘制浅色背景（可关闭）。
若同目录存在 ansatz_candidates_<tag>.npz，默认沿用 plot_phase_diagram.py 的
sqrt3/order13 近简并改判规则对背景着色（阈值 --tie-tol，默认 1e-5），
不修改能量曲线本身。

用法 (需在项目目录 3Jkagome_jax_v00 下运行):
  # 默认同时画固定 J1 与固定 J2 两组图，固定值取 0.2,0.4,0.6,0.8,1.0
  python plot_energy_cuts.py

  # 固定 J1=0.5,1.0，画 E(J2)（两个面板）
  python plot_energy_cuts.py --j1 0.5 1.0

  # 固定 J2=0.4,0.8，画 E(J1)
  python plot_energy_cuts.py --j2 0.4 0.8

  # 自定义输入/输出与 y 轴范围
  python plot_energy_cuts.py --j1 0.5 -o results/e_cut_j1_0.5.png --ylim -0.6 -0.3
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_phase_diagram import (
    DEFAULT_TIE_TOL,
    apply_sqrt3_order13_tie_rule,
    candidate_file_for,
)


DEFAULT_FIXED_VALUES = (0.2, 0.4, 0.6, 0.8, 1.0)
ANSATZ_COLORS = {
    "order13": "#1f77b4",
    "q0": "#2ca02c",
    "sqrt3": "#ff7f0e",
}
ANSATZ_LABELS = {
    "order13": "(1/3,1/3) order13",
    "q0": "q=0",
    "sqrt3": "sqrt3",
}


def _snap_value(values, target, name):
    """将用户给定的固定参数值对齐到最近的扫描网格值。"""
    values = np.asarray(values, dtype=float)
    idx = int(np.argmin(np.abs(values - target)))
    snapped = float(values[idx])
    if abs(snapped - target) > 1e-6:
        print(f"提示: {name}={target:g} 不在网格上，已对齐到最近网格点 {name}={snapped:g}")
    return idx, snapped


def _shade_ansatz_regions(ax, x_axis, labels_1d):
    """沿 x 方向给 ansatz 相区铺浅色背景 (labels_1d 与 x_axis 等长)。"""
    x_axis = np.asarray(x_axis, dtype=float)
    labels_1d = np.asarray(labels_1d).astype(str)
    n = x_axis.size
    if n == 0:
        return
    # 每个格点占据 [x_i - dx/2, x_i + dx/2] 的区间
    step = float(np.median(np.diff(x_axis))) if n > 1 else 1.0
    edges = np.concatenate(([x_axis[0] - 0.5 * step], 0.5 * (x_axis[:-1] + x_axis[1:]), [x_axis[-1] + 0.5 * step]))
    start = 0
    for i in range(1, n + 1):
        if i == n or labels_1d[i] != labels_1d[start]:
            name = labels_1d[start]
            color = ANSATZ_COLORS.get(name, "#999999")
            ax.axvspan(edges[start], edges[i], color=color, alpha=0.14, lw=0, zorder=0)
            start = i


def plot_energy_cuts(
    scan,
    cut_values,
    fixed_axis,
    labels=None,
    sharey=False,
    ylim=None,
    shading=True,
    save_path="energy_cuts.png",
    note=None,
):
    """绘制一维能量切片图。

    fixed_axis="J1": 固定 J1 (cut_values 为若干个 J1 值)，横轴为 J2；
    fixed_axis="J2": 固定 J2 (cut_values 为若干个 J2 值)，横轴为 J1。
    labels 为 (nJ1, nJ2) 的 ansatz 标签数组，用于相区背景着色。
    """
    if fixed_axis not in ("J1", "J2"):
        raise ValueError(f"fixed_axis 必须是 'J1' 或 'J2'，实际为 {fixed_axis!r}")
    j1_axis = np.asarray(scan["J1"], dtype=float).ravel()
    j2_axis = np.asarray(scan["J2"], dtype=float).ravel()
    energy = np.asarray(scan["energy_per_site"], dtype=float)
    if energy.ndim != 2 or energy.shape != (j1_axis.size, j2_axis.size):
        raise ValueError(
            f"energy_per_site 形状应为 ({j1_axis.size}, {j2_axis.size})，实际为 {energy.shape}"
        )
    labels_arr = None
    if labels is not None:
        labels_arr = np.asarray(labels).astype(str)
        if labels_arr.shape != energy.shape:
            raise ValueError("ansatz 标签数组形状与 energy_per_site 不一致")

    fixed_values = list(cut_values) if cut_values is not None else list(DEFAULT_FIXED_VALUES)
    if not fixed_values:
        fixed_values = list(DEFAULT_FIXED_VALUES)

    panels = []
    for target in fixed_values:
        if fixed_axis == "J1":
            idx, snapped = _snap_value(j1_axis, target, "J1")
            e_cut = energy[idx, :]
            x_axis = j2_axis
            lab_cut = labels_arr[idx, :] if labels_arr is not None else None
            xlabel = r"$J_2 / J_h$"
            panel_title = rf"fixed $J_1={snapped:g}$"
        else:
            idx, snapped = _snap_value(j2_axis, target, "J2")
            e_cut = energy[:, idx]
            x_axis = j1_axis
            lab_cut = labels_arr[:, idx] if labels_arr is not None else None
            xlabel = r"$J_1 / J_h$"
            panel_title = rf"fixed $J_2={snapped:g}$"
        panels.append((snapped, x_axis, e_cut, lab_cut, xlabel, panel_title))

    n = len(panels)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.4 * ncols, 4.1 * nrows),
        sharey=sharey, squeeze=False,
    )
    axes_flat = axes.ravel()
    all_names = set()
    for _, _, _, lab_cut, _, _ in panels:
        if lab_cut is not None:
            all_names.update(np.unique(lab_cut).tolist())
    legend_handles = [
        Patch(
            facecolor=ANSATZ_COLORS[name],
            alpha=0.25,
            edgecolor="none",
            label=ANSATZ_LABELS.get(name, name),
        )
        for name in ("order13", "q0", "sqrt3")
        if name in all_names
    ] if shading else []
    for ax, (snapped, x_axis, e_cut, lab_cut, xlabel, panel_title) in zip(axes_flat, panels):
        if shading and lab_cut is not None:
            _shade_ansatz_regions(ax, x_axis, lab_cut)
        ax.plot(x_axis, e_cut, color="black", lw=1.4, marker="o", ms=2.6, zorder=3)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(r"$E/N$ (per site)", fontsize=11)
        ax.set_title(panel_title, fontsize=12)
        ax.grid(True, alpha=0.35, ls="--", lw=0.6)
        ax.set_xlim(x_axis.min() - 0.01, x_axis.max() + 0.01)
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])
        ax.tick_params(labelsize=10)
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    title = (
        f"Energy per site cuts (fixed {fixed_axis})"
        + (f" — {note}" if note else "")
    )
    fig.suptitle(title, fontsize=13)
    if legend_handles:
        fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
                   frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02 + 0.03 / nrows))
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.97))
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _compose_output(prefix_or_path, family, both):
    """两组图同时输出时，在给定输出名后追加 _J1fixed/_J2fixed 后缀。"""
    suffix = "_J1fixed" if family == "J1" else "_J2fixed"
    if not both:
        return prefix_or_path
    root, ext = os.path.splitext(prefix_or_path)
    if ext.lower() not in (".png", ".pdf", ".svg", ".jpg", ".jpeg"):
        root, ext = prefix_or_path, ".png"
    return f"{root}{suffix}{ext}"


def main():
    parser = argparse.ArgumentParser(description="绘制固定 J1 或固定 J2 的能量一维切片")
    parser.add_argument(
        "input", nargs="?",
        default=os.path.join("results", "phase_scan2d_Jh1_S0.5_L4.npz"),
        help="二维扫描 npz 路径 (默认: results/phase_scan2d_Jh1_S0.5_L4.npz)",
    )
    parser.add_argument(
        "--j1", nargs="+", type=float, default=None,
        help="固定 J1 取值列表（横轴为 J2，画 E/N vs J2）",
    )
    parser.add_argument(
        "--j2", nargs="+", type=float, default=None,
        help="固定 J2 取值列表（横轴为 J1，画 E/N vs J1）",
    )
    parser.add_argument(
        "-o", "--output", default="",
        help=("输出 PNG 路径。默认与输入同目录的 energy_cuts_J<1/2>fixed_<tag>.png；"
              "同时画两组（--j1 与 --j2 或默认两组）时视为公共前缀，自动追加 _J1fixed/_J2fixed"),
    )
    parser.add_argument(
        "--candidate-file", default="",
        help="候选能量 npz 路径；默认使用与输入同目录的 ansatz_candidates_<tag>.npz (存在时)",
    )
    parser.add_argument(
        "--tie-tol", type=float, default=DEFAULT_TIE_TOL,
        help=(f"sqrt3/order13 近简并优先 order13 的能量阈值 |Δ(E/N)| (默认 {DEFAULT_TIE_TOL:g}，"
              "仅影响相区背景着色；设 0 关闭该规则)"),
    )
    parser.add_argument(
        "--no-shading", dest="shading", action="store_false", default=True,
        help="不绘制 ansatz 相区背景色块",
    )
    parser.add_argument(
        "--sharey", action="store_true", default=False,
        help="所有切片面板共用 y 轴范围（默认各面板自动）",
    )
    parser.add_argument(
        "--ylim", nargs=2, type=float, metavar=("LOW", "HIGH"), default=None,
        help="手动指定 y 轴范围 (E/N)",
    )
    args = parser.parse_args()
    if not np.isfinite(args.tie_tol) or args.tie_tol < 0:
        raise SystemExit(f"--tie-tol 必须为非负有限数，实际为 {args.tie_tol}")
    if not os.path.isfile(args.input):
        raise SystemExit(f"找不到输入文件: {args.input} (请在项目目录下运行)")

    with np.load(args.input, allow_pickle=False) as d:
        scan = {k: d[k] for k in d.files}
    if "energy_per_site" not in scan:
        raise SystemExit(f"输入 {args.input} 缺少 'energy_per_site' 字段")
    if "J1" not in scan or "J2" not in scan:
        raise SystemExit(f"输入 {args.input} 缺少 'J1' 或 'J2' 坐标")

    labels = np.asarray(scan["ansatz"]).astype(str).copy() if "ansatz" in scan else None
    note = None
    if labels is not None and args.tie_tol > 0:
        candidate_path = args.candidate_file or candidate_file_for(args.input)
        if os.path.isfile(candidate_path):
            with np.load(candidate_path, allow_pickle=False) as d:
                candidates = {k: d[k] for k in d.files}
            labels, reassigned = apply_sqrt3_order13_tie_rule(scan, candidates, args.tie_tol)
            note = (
                f"tie rule |Δ(E/N)| < {args.tie_tol:g}: "
                f"{len(reassigned)} sqrt3→order13"
            )
        elif args.candidate_file:
            raise SystemExit(f"找不到候选能量文件: {candidate_path}")

    do_j1 = args.j1 is not None or (args.j2 is None)
    do_j2 = args.j2 is not None or (args.j1 is None)
    both = do_j1 and do_j2

    base = os.path.basename(args.input)
    stem = os.path.splitext(base)[0]
    tag = stem[len("phase_scan2d_"):] if stem.startswith("phase_scan2d_") else stem
    out_dir = os.path.dirname(args.input) or "."
    outputs = []
    if do_j1:
        out = args.output or os.path.join(out_dir, f"energy_cuts_J1fixed_{tag}.png")
        if both and args.output:
            out = _compose_output(out, "J1", both)
        outputs.append(plot_energy_cuts(
            scan, args.j1, "J1", labels=labels, sharey=args.sharey,
            ylim=args.ylim, shading=args.shading, save_path=out, note=note,
        ))
    if do_j2:
        out = args.output or os.path.join(out_dir, f"energy_cuts_J2fixed_{tag}.png")
        if both and args.output:
            out = _compose_output(out, "J2", both)
        outputs.append(plot_energy_cuts(
            scan, args.j2, "J2", labels=labels, sharey=args.sharey,
            ylim=args.ylim, shading=args.shading, save_path=out, note=note,
        ))
    for out in outputs:
        print(f"能量切片图已保存: {out}")
    if note:
        print(f"背景着色规则: {note}")


if __name__ == "__main__":
    main()
