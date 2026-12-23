"""
27-site 3J Kagome 光谱后处理与单动量点谱线绘图脚本
"""

import argparse
import os
import numpy as np
from IO import load_spectral_data
from visualization import plot_spectral_intensity, plot_momentum_point_spectrum


def main():
    parser = argparse.ArgumentParser(description="27-Site 3J Kagome 光谱数据分析和可视化")
    parser.add_argument("--load", type=str, required=True, help="已保存的光谱 .dat.npz 文件路径")
    parser.add_argument("--k-index", type=int, default=None, help="指定动量点索引")
    parser.add_argument("--plot-all", action="store_true", help="绘制所有高对称点的单点频谱")
    parser.add_argument("--vmax", type=float, default=None, help="热力图色标上限")

    args = parser.parse_args()
    data = load_spectral_data(args.load)
    L1 = int(data.get("L1", 0))
    base_name = os.path.splitext(os.path.basename(args.load))[0]

    os.makedirs("results", exist_ok=True)
    intensity = data["spectral_intensity"]
    vmax = args.vmax if args.vmax is not None else float(np.percentile(intensity, 99.0)) * 1.2

    out_map = f"results/{base_name}_heatmap.png"
    plot_spectral_intensity(
        data["k_distances"],
        data["omega_idx"],
        intensity,
        list(data["k_tick_positions"]),
        list(data["k_tick_labels"]),
        title=f"{base_name}",
        intensity_range=(0.0, vmax),
        save_path=out_map,
    )
    print(f"热力图已保存: {out_map}")

    if args.plot_all:
        for idx_t, (pos, label) in enumerate(zip(data["k_tick_positions"], data["k_tick_labels"])):
            k_idx = int(np.argmin(np.abs(data["k_distances"] - pos)))
            safe_lbl = str(label).replace("/", "_").replace("'", "p") or f"pt{idx_t}"
            out_pt = f"results/{base_name}_pt_{safe_lbl}.png"
            plot_momentum_point_spectrum(data, L1, k_index=k_idx, save_path=out_pt, name=base_name)
            print(f"单点频谱已保存: {out_pt}")
    else:
        out_pt = f"results/{base_name}_single.png"
        plot_momentum_point_spectrum(data, L1, k_index=args.k_index, save_path=out_pt, name=base_name)
        print(f"单点频谱已保存: {out_pt}")


if __name__ == "__main__":
    main()
