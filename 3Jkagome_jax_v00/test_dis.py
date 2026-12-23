"""
快速绘制已保存 27-site 3J Kagome 鞍点的 27 条自旋子色散能带脚本
"""

import argparse
import os
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from IO import create_bond_table_file, convert_bond_table_to_jax_array, read_results_from_file
from bogoliubov_transform_jax import Bogoliubov_transform_2_jax
from lattice_utils import get_kagome3j_path, rlu_to_cell_momentum
from visualization import plot_dispersion


def main() -> None:
    parser = argparse.ArgumentParser(description="快速绘制 27-site 3J kagome 自旋子色散关系")
    parser.add_argument("--load", type=str, default="results/swb_3Jkag27_J11_J20.4_Jh1_L4.npz",
                        help="鞍点 .npz/.dat 文件路径")
    parser.add_argument("--path", type=str, default="H0", choices=["H0", "MK", "extended"])
    parser.add_argument("--n_k", type=int, default=24)
    args = parser.parse_args()

    data = read_results_from_file(args.load)
    bond_tab, n_spin, _ = create_bond_table_file(verbose=False)
    bond_tab_jax = jnp.asarray(convert_bond_table_to_jax_array(bond_tab), dtype=jnp.float64)

    q_rlu, q_dist, tick_pos, tick_labels = get_kagome3j_path(args.path, n_points_per_segment=args.n_k)
    q_cell = rlu_to_cell_momentum(q_rlu)

    _, ek = Bogoliubov_transform_2_jax(
        q_cell[:, 0], q_cell[:, 1],
        jnp.asarray(data["A"]), jnp.asarray(data["B"]), jnp.asarray(data["lam"]),
        float(data["J1"]), float(data["J2"]), float(data["Jh"]),
        bond_tab_jax, spin_n=n_spin,
    )
    ek_bands = np.sort(np.real(np.asarray(ek[:, :n_spin])), axis=1)

    os.makedirs("results", exist_ok=True)
    out = f"results/dispersion_quick_{args.path}.png"
    plot_dispersion(
        q_dist, ek_bands, tick_pos, tick_labels,
        title=f"27-Site 3J Kagome Dispersion (J1={data['J1']}, J2={data['J2']}, Jh={data['Jh']})",
        save_path=out,
    )
    print(f"色散图已保存: {out} (最小能隙 = {float(np.min(ek_bands)):.5f})")


if __name__ == "__main__":
    main()
