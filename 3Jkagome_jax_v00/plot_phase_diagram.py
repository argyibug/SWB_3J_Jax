"""
从二维网格扫描结果 results/phase_scan2d_*.npz 绘制最低能量 ansatz 相图（离散 heatmap）。

每个格点按 auto 选出的最低能量 ansatz 着色:
  order13 -> 蓝色, sqrt3 -> 橙色, q=0 -> 绿色,
  未收敛格点（scan['converged'] 为 False，默认）-> 灰色

简并优先规则（阈值 --tie-tol，默认 1e-5）:
  若某格点被 auto 选为 sqrt3，但 sqrt3 与 order13 的候选能量差
  |E_sqrt3 - E_order13| / site < tie-tol，则绘图时优先改判为 order13（蓝色）。
  候选能量从同目录的 ansatz_candidates_<tag>.npz 读取（可用 --candidate-file 指定）。
  该规则只影响着色，不修改原始扫描 npz 或单点结果。

用法 (需在项目目录 3Jkagome_jax_v00 下运行):
  python plot_phase_diagram.py
  python plot_phase_diagram.py results/phase_scan2d_Jh1_S0.5_L4.npz
  python plot_phase_diagram.py results/phase_scan2d_Jh1_S0.5_L4.npz -o results/my_phase_diagram.png
  python plot_phase_diagram.py --tie-tol 1e-5        # 默认即 1e-5；设 0 关闭简并优先规则
  python plot_phase_diagram.py --show-unconverged    # 未收敛点也按 fallback ansatz 着色
"""

import argparse
import os

import numpy as np

from visualization import plot_ansatz_phase_diagram_2d


DEFAULT_TIE_TOL = 1e-5
VALID_DENSITY_ERR = 1e-4
UNCONVERGED_LABEL = "unconverged"


def candidate_file_for(input_path: str) -> str:
    """返回与 phase_scan2d_<tag>.npz 配套的候选能量文件路径。"""
    base = os.path.basename(input_path)
    stem = os.path.splitext(base)[0]
    tag = stem[len("phase_scan2d_"):] if stem.startswith("phase_scan2d_") else stem
    return os.path.join(os.path.dirname(input_path) or ".", f"ansatz_candidates_{tag}.npz")


def apply_sqrt3_order13_tie_rule(scan, candidates, tie_tol):
    """对 sqrt3/order13 近简并点按绘制偏好改判为 order13。

    仅当原始 auto 标签为 sqrt3、两个候选都有效且
    |E_sqrt3 - E_order13| / site < tie_tol 时改判。返回
    (用于绘图的 ansatz 标签数组, 改判记录列表)；不修改传入的 scan。
    """
    labels = np.asarray(scan["ansatz"]).astype(str).copy()
    reassigned = []
    if tie_tol <= 0:
        return labels, reassigned

    j1_axis = np.asarray(scan["J1"], dtype=float).ravel()
    j2_axis = np.asarray(scan["J2"], dtype=float).ravel()
    names = [str(name) for name in np.asarray(candidates["ansatz_order"]).ravel()]
    if "order13" not in names or "sqrt3" not in names:
        raise ValueError("候选能量文件缺少 order13 或 sqrt3 候选")
    i13 = names.index("order13")
    i3 = names.index("sqrt3")

    energies = np.asarray(candidates["energy_per_site"], dtype=float)
    if energies.ndim != 2 or energies.shape[1] != len(names):
        raise ValueError(
            f"候选能量 energy_per_site 形状应为 (n_points, {len(names)})，实际为 {energies.shape}"
        )
    n_points = energies.shape[0]
    for key in ("J1", "J2"):
        if key not in candidates or np.asarray(candidates[key]).size != n_points:
            raise ValueError(f"候选能量文件缺少与 {n_points} 个点匹配的 {key} 坐标")
    c_j1 = np.asarray(candidates["J1"], dtype=float).ravel()
    c_j2 = np.asarray(candidates["J2"], dtype=float).ravel()

    field_err = np.zeros(energies.shape)
    density_err = np.zeros(energies.shape)
    has_field_err = "field_err" in candidates
    has_density_err = "density_err" in candidates
    converged = np.ones(energies.shape, dtype=bool)
    if has_field_err:
        field_err = np.asarray(candidates["field_err"], dtype=float)
    if has_density_err:
        density_err = np.asarray(candidates["density_err"], dtype=float)
    if "converged" in candidates:
        converged = np.asarray(candidates["converged"]).astype(bool)

    for ip in range(n_points):
        ix = int(np.argmin(np.abs(j1_axis - c_j1[ip])))
        iy = int(np.argmin(np.abs(j2_axis - c_j2[ip])))
        if not np.isclose(j1_axis[ix], c_j1[ip], rtol=0.0, atol=1e-9) or not np.isclose(
            j2_axis[iy], c_j2[ip], rtol=0.0, atol=1e-9
        ):
            raise ValueError(
                f"候选能量点 (J1={c_j1[ip]:g}, J2={c_j2[ip]:g}) 不在扫描网格中"
            )
        if labels[ix, iy] != "sqrt3":
            continue
        e13 = energies[ip, i13]
        e3 = energies[ip, i3]
        order13_valid = np.isfinite(e13) and bool(converged[ip, i13])
        if has_field_err:
            order13_valid = order13_valid and np.isfinite(field_err[ip, i13])
        if has_density_err:
            order13_valid = order13_valid and float(density_err[ip, i13]) < VALID_DENSITY_ERR

        has_sqrt3_diag = (
            (has_field_err and np.isfinite(field_err[ip, i3]))
            or (has_density_err and np.isfinite(density_err[ip, i3]))
            or bool(converged[ip, i3])
        )
        if not np.isfinite(e3):
            sqrt3_valid = False
        elif has_sqrt3_diag:
            sqrt3_valid = bool(converged[ip, i3])
            if has_field_err:
                sqrt3_valid = sqrt3_valid and np.isfinite(field_err[ip, i3])
            if has_density_err:
                sqrt3_valid = sqrt3_valid and float(density_err[ip, i3]) < VALID_DENSITY_ERR
        else:
            # 部分重算生成的候选文件仅记录 order13 诊断，sqrt3 能量直接来自扫描结果
            sqrt3_valid = (
                bool(np.isclose(e3, float(scan["energy_per_site"][ix, iy]), rtol=1e-9, atol=1e-8))
                if "energy_per_site" in scan
                else True
            )

        if not (order13_valid and sqrt3_valid):
            continue
        diff = e3 - e13
        if abs(diff) < tie_tol:
            labels[ix, iy] = "order13"
            reassigned.append(
                {
                    "J1": float(j1_axis[ix]),
                    "J2": float(j2_axis[iy]),
                    "e_order13": float(e13),
                    "e_sqrt3": float(e3),
                    "diff": float(diff),
                }
            )
    return labels, reassigned


def apply_convergence_mask(scan, labels):
    """将 scan['converged'] 为 False 的格点标为 'unconverged'（返回掩码与标签副本）。"""
    # 用 object 数组避免 numpy 定长 Unicode 截断较长的 'unconverged' 标签
    labels = np.asarray(labels).astype(str).astype(object).copy()
    if "converged" not in scan:
        return labels, np.zeros(labels.shape, dtype=bool)
    converged = np.asarray(scan["converged"]).astype(bool)
    if converged.shape != labels.shape:
        raise ValueError(
            f"scan['converged'] 形状应为 {labels.shape}，实际为 {converged.shape}"
        )
    invalid = ~converged
    labels[invalid] = UNCONVERGED_LABEL
    return labels, invalid


def main():
    parser = argparse.ArgumentParser(description="绘制 J1-J2 最低能量 ansatz 相图热图")
    parser.add_argument(
        "input", nargs="?",
        default=os.path.join("results", "phase_scan2d_Jh1_S0.5_L4.npz"),
        help="二维扫描 npz 路径 (默认: results/phase_scan2d_Jh1_S0.5_L4.npz)",
    )
    parser.add_argument(
        "-o", "--output", default="",
        help="输出 PNG 路径; 默认与输入同目录的 phase_diagram_<tag>.png",
    )
    parser.add_argument(
        "--annotate", dest="annotate", action="store_true", default=None,
        help="强制在每个格点内叠加 ansatz 文字 (默认 <=20x20 自动开启，更密网格自动关闭)",
    )
    parser.add_argument(
        "--no-annotate", dest="annotate", action="store_false",
        help="不在格点内叠加 ansatz 文字",
    )
    parser.add_argument(
        "--tie-tol", type=float, default=DEFAULT_TIE_TOL,
        help=(f"sqrt3/order13 近简并优先 order13 的能量阈值 |Δ(E/N)| (默认 {DEFAULT_TIE_TOL:g}，"
              "按每格点能量；设 0 关闭该规则)"),
    )
    parser.add_argument(
        "--candidate-file", default="",
        help="候选能量 npz 路径；默认使用与输入同目录的 ansatz_candidates_<tag>.npz (存在时)",
    )
    parser.add_argument(
        "--show-unconverged", action="store_true",
        help="未收敛格点按 scan 中的 fallback ansatz 着色（默认用灰色标出）",
    )
    args = parser.parse_args()
    if not np.isfinite(args.tie_tol) or args.tie_tol < 0:
        raise SystemExit(f"--tie-tol 必须为非负有限数，实际为 {args.tie_tol}")

    if not os.path.isfile(args.input):
        raise SystemExit(f"找不到输入文件: {args.input} (请在项目目录下运行)")
    with np.load(args.input, allow_pickle=False) as d:
        scan = {k: d[k] for k in d.files}
    if "ansatz" not in scan:
        raise SystemExit(f"输入 {args.input} 缺少 'ansatz' 字段")
    if scan["ansatz"].ndim != 2:
        raise SystemExit(f"输入 {args.input} 不是二维网格扫描结果 (ansatz.ndim={scan['ansatz'].ndim})")
    if "J1" not in scan or "J2" not in scan:
        raise SystemExit(f"输入 {args.input} 缺少 'J1' 或 'J2' 坐标")

    candidate_path = args.candidate_file or candidate_file_for(args.input)
    labels = np.asarray(scan["ansatz"]).astype(str).copy()
    reassigned = []
    note = None
    if args.tie_tol > 0:
        if os.path.isfile(candidate_path):
            with np.load(candidate_path, allow_pickle=False) as d:
                candidates = {k: d[k] for k in d.files}
            labels, reassigned = apply_sqrt3_order13_tie_rule(scan, candidates, args.tie_tol)
            note = (
                f"sqrt3/order13 tie rule: |Δ(E/N)| < {args.tie_tol:g} → order13"
                f" ({len(reassigned)} point{'s' if len(reassigned) != 1 else ''} reassigned)"
            )
        elif args.candidate_file:
            raise SystemExit(f"找不到候选能量文件: {candidate_path}")
        else:
            print(
                f"提示: 未找到候选能量文件 {candidate_path}，跳过 sqrt3/order13 简并优先规则；"
                "可用 --candidate-file 指定，或 --tie-tol 0 显式关闭。"
            )

    n_invalid = 0
    if not args.show_unconverged and "converged" in scan:
        labels, invalid = apply_convergence_mask(scan, labels)
        n_invalid = int(invalid.sum())
        if n_invalid:
            mask_note = f"{n_invalid} unconverged points shown in gray"
            note = f"{note}\n{mask_note}" if note else mask_note

    if args.output:
        out = args.output
    else:
        base = os.path.basename(args.input)
        stem = os.path.splitext(base)[0]
        tag = stem[len("phase_scan2d_"):] if stem.startswith("phase_scan2d_") else stem
        out = os.path.join(os.path.dirname(args.input) or ".", f"phase_diagram_{tag}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    scan_plot = dict(scan)
    scan_plot["ansatz"] = labels
    plot_kwargs = dict(annotate=args.annotate, note=note, save_path=out)
    if n_invalid:
        plot_kwargs.update(
            ansatz_order=("order13", "sqrt3", "q0", UNCONVERGED_LABEL),
            colors={
                "order13": "#1f77b4",
                "sqrt3": "#ff7f0e",
                "q0": "#2ca02c",
                UNCONVERGED_LABEL: "#7f7f7f",
            },
            display_names={
                "order13": "order13",
                "sqrt3": "sqrt3",
                "q0": "q=0",
                UNCONVERGED_LABEL: "unconverged",
            },
        )
    plot_ansatz_phase_diagram_2d(scan_plot, **plot_kwargs)

    names, counts = np.unique(labels, return_counts=True)
    print(f"相图已保存: {out}")
    print(f"网格大小: {labels.shape[0]} x {labels.shape[1]} = {labels.size} 点")
    for name, cnt in zip(names.tolist(), counts.tolist()):
        print(f"  {name:8s}: {cnt:4d} 点 ({100.0 * cnt / labels.size:.1f}%)")
    if note:
        print(f"着色规则: {note}")
    for rec in reassigned:
        print(
            f"  简并改判 sqrt3 → order13: (J1={rec['J1']:g}, J2={rec['J2']:g}), "
            f"E_order13={rec['e_order13']:.12f}, E_sqrt3={rec['e_sqrt3']:.12f}, "
            f"Δ={rec['diff']:.3e}"
        )


if __name__ == "__main__":
    main()
