"""
27-site 3J Kagome 可视化模块

支持:
- 27 条自旋子能带色散关系绘图 (plot_dispersion)
- 单通道 / 多通道动态自旋结构因子热力图 (plot_spectral_intensity, plot_multiple_spectral_channels)
- 2D 静态自旋结构因子 S(k_x/π, k_y/π) 热力图 + 三重布里渊区六边形叠加 (plot_static_ssf_2d, 对照论文 Fig. 2)
- 有序相 -> 无序相参数扫描诊断图 (plot_phase_transition_scan, 对照论文 Fig. 3)
- 单动量点一维频谱 (plot_momentum_point_spectrum)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from lattice_utils import get_bz_hexagons_cart, get_kagome9_tiled_hexagons, CHARACTERISTIC_Q_RLU, rlu_to_cartesian

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    pass
sns.set_palette("husl")


def create_publication_ready_plots():
    """设置发表质量的图表样式。"""
    plt.rcParams.update({
        "font.size": 12,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "FreeSerif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.usetex": False,
        "figure.figsize": [8, 6],
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.8,
        "grid.alpha": 0.3,
        "legend.frameon": True,
    })


create_publication_ready_plots()


def plot_dispersion(
    k_distances: np.ndarray,
    eigenvalues: np.ndarray,
    k_tick_positions: List[float],
    k_labels: List[str],
    title: str = "27-Site 3J Kagome Spinon Dispersion",
    ylabel: str = r"$\varepsilon(\mathbf{k}) / J_{\bigcirc}$",
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """绘制 27 条自旋子色散能带 (高亮最低能带以便观察能隙闭合/打开)。"""
    fig, ax = plt.subplots(figsize=figsize)

    if eigenvalues.ndim == 1:
        ax.plot(k_distances, eigenvalues, color="#1f5aa6", linewidth=2.0, label="Lowest band")
    else:
        # 按每个 k 点从小到大排序，确保第 0 列始终为最低能带
        ev_sorted = np.sort(np.real(eigenvalues), axis=1)
        n_bands = ev_sorted.shape[1]
        cmap = plt.cm.viridis(np.linspace(0.15, 0.9, n_bands))
        for i in range(1, n_bands):
            ax.plot(k_distances, ev_sorted[:, i], color=cmap[i], linewidth=1.1, alpha=0.8)
        ax.plot(
            k_distances, ev_sorted[:, 0], color="#d62728", linewidth=2.2,
            label=f"Lowest band (gap={float(np.min(ev_sorted[:, 0])):.4f})", zorder=5
        )
        ax.legend(loc="upper right")

    ax.set_ylim(bottom=0.0)
    for pos in k_tick_positions:
        ax.axvline(pos, color="gray", linestyle="--", alpha=0.6, linewidth=0.9)

    ax.set_xticks(k_tick_positions)
    ax.set_xticklabels(k_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_spectral_intensity(
    k_distances: np.ndarray,
    omega: np.ndarray,
    spectral_data: np.ndarray,
    k_tick_positions: List[float],
    k_labels: List[str],
    title: str = "Spectral Intensity",
    xlabel: str = "",
    ylabel: str = r"$\omega / J_{\bigcirc}$",
    omega_range: Optional[Tuple[float, float]] = None,
    intensity_range: Optional[Tuple[float, float]] = None,
    colormap: str = "inferno",
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """绘制单个通道的动态自旋结构因子热力图 S(q, ω)。"""
    fig, ax = plt.subplots(figsize=figsize)
    K_grid, Omega_grid = np.meshgrid(k_distances, omega)

    if intensity_range:
        vmin, vmax = intensity_range
        im = ax.pcolormesh(K_grid, Omega_grid, spectral_data, cmap=colormap, vmin=vmin, vmax=vmax, shading="auto")
    else:
        im = ax.pcolormesh(K_grid, Omega_grid, spectral_data, cmap=colormap, shading="auto")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r"$S(\mathbf{q}, \omega)$")

    if omega_range:
        ax.set_ylim(omega_range)

    for pos in k_tick_positions:
        ax.axvline(pos, color="white", linestyle="--", alpha=0.35, linewidth=0.8)

    ax.set_xticks(k_tick_positions)
    ax.set_xticklabels(k_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_multiple_spectral_channels(
    k_distances: np.ndarray,
    omega: np.ndarray,
    spectral_data_list: List[np.ndarray],
    channel_names: List[str],
    k_tick_positions: List[float],
    k_labels: List[str],
    main_title: str = "3J Kagome Dynamical Spin Structure Factor",
    omega_range: Optional[Tuple[float, float]] = None,
    intensity_ranges: Optional[List[Optional[Tuple[float, float]]]] = None,
    colormap: str = "inferno",
    figsize: Tuple[int, int] = (14, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """绘制多通道动态光谱拼图。"""
    n_channels = len(spectral_data_list)
    if n_channels <= 2:
        nrows, ncols = 1, n_channels
    elif n_channels <= 4:
        nrows, ncols = 2, 2
    else:
        nrows = int(np.ceil(n_channels / 3))
        ncols = 3

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes_list = [axes] if n_channels == 1 else list(np.asarray(axes).flatten())
    K_grid, Omega_grid = np.meshgrid(k_distances, omega)

    for i, (spectral_data, name) in enumerate(zip(spectral_data_list, channel_names)):
        ax = axes_list[i]
        irange = intensity_ranges[i] if (intensity_ranges and i < len(intensity_ranges)) else None
        if irange is not None:
            im = ax.pcolormesh(K_grid, Omega_grid, spectral_data, cmap=colormap, vmin=irange[0], vmax=irange[1], shading="auto")
        else:
            im = ax.pcolormesh(K_grid, Omega_grid, spectral_data, cmap=colormap, shading="auto")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Intensity")
        if omega_range:
            ax.set_ylim(omega_range)
        for pos in k_tick_positions:
            ax.axvline(pos, color="white", linestyle="--", alpha=0.3, linewidth=0.8)
        ax.set_xticks(k_tick_positions)
        ax.set_xticklabels(k_labels)
        ax.set_ylabel(r"$\omega / J_{\bigcirc}$")
        ax.set_title(name)

    for i in range(n_channels, len(axes_list)):
        axes_list[i].set_visible(False)

    fig.suptitle(main_title, fontsize=15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_static_ssf_2d(
    kx_over_pi: np.ndarray,
    ky_over_pi: np.ndarray,
    s_tot_2d: np.ndarray,
    title: str = r"Static Spin Structure Factor $S(\mathbf{k})$",
    colormap: str = "inferno",
    vmax: Optional[float] = None,
    show_bz: bool = True,
    show_markers: bool = True,
    figsize: Tuple[int, int] = (7, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    绘制 2D 静态自旋结构因子 S(k_x/π, k_y/π) 热力图，并叠加论文 2609.11745v1.pdf Fig. 2 中的三重布里渊区:
    - 黑色虚线六边形: 1-site 三角网格扩展 BZ
    - 白色虚线六边形: 3-site kagome BZ
    - 7 个平铺绿色实线六边形: 9-site 3J 模型 BZ
    """
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.pcolormesh(
        kx_over_pi, ky_over_pi, s_tot_2d,
        cmap=colormap, vmin=0.0, vmax=vmax, shading="auto"
    )
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r"$S(\mathbf{k})$")

    if show_bz:
        bz = get_bz_hexagons_cart()
        for idx_h, h9 in enumerate(get_kagome9_tiled_hexagons()):
            ax.plot(h9[:, 0], h9[:, 1],
                    color="#00cc00", linestyle="-", linewidth=1.4,
                    label="9-site 3J BZ" if idx_h == 0 else None)
        ax.plot(bz["kagome_3site"][:, 0], bz["kagome_3site"][:, 1],
                color="white", linestyle="--", linewidth=1.3, label="3-site kagome BZ")
        ax.plot(bz["triangular_1site"][:, 0], bz["triangular_1site"][:, 1],
                color="black", linestyle="--", linewidth=1.4, label="1-site BZ")

    if show_markers:
        for name in ("K1", "K2", "M1", "M2"):
            q_pi = rlu_to_cartesian(CHARACTERISTIC_Q_RLU[name]) / np.pi
            ax.scatter([q_pi[0]], [q_pi[1]], s=36, facecolors="none", edgecolors="cyan", linewidths=1.5, zorder=6)
            ax.text(q_pi[0] + 0.08, q_pi[1] + 0.06, name, color="cyan", fontsize=10, fontweight="bold", zorder=7)

    ax.set_xlabel(r"$k_x / \pi$")
    ax.set_ylabel(r"$k_y / \pi$")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_phase_transition_scan(
    scan_data: Dict[str, np.ndarray],
    x_key: str = "J2",
    title: str = "3J Kagome Order-to-Disorder Phase Scan (27-site SBMFT)",
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """绘制固定 J1 扫描 J2 时的能量、能隙、凝聚密度与静态结构因子 S(K1), S(K2), S(M1), S(M2) 演化图。"""
    x = np.asarray(scan_data[x_key], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)

    # 1. 基态能量
    ax = axes[0, 0]
    ax.plot(x, scan_data["energy_per_site"], "o-", color="#1f5aa6", linewidth=2.0)
    ax.set_ylabel(r"$E / N$ ($J_{\bigcirc}$)")
    ax.set_title("Mean-Field Energy per Site")
    ax.grid(True, alpha=0.3)

    # 2. 最小自旋子能隙与凝聚密度
    ax = axes[0, 1]
    l1 = ax.plot(x, scan_data["spinon_gap"], "o-", color="#d62728", linewidth=2.0, label=r"Spinon gap $\Delta_{\min}$")
    ax.set_ylabel(r"$\Delta_{\min}$", color="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.plot(x, scan_data["condensate_density"], "s--", color="#2ca02c", linewidth=1.8, label=r"Condensate $n_c$")
    ax2.set_ylabel(r"$n_c$", color="#2ca02c")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=9)
    ax.set_title("Spinon Gap & Condensate Density")
    ax.grid(True, alpha=0.3)

    # 3. S(K1) & S(K2) (对应论文 Fig. 3(a,b))
    ax = axes[1, 0]
    ax.plot(x, scan_data["S_K1"], "o-", color="#d62728", linewidth=2.0, label=r"$S(\mathbf{K}_1)$")
    ax.plot(x, scan_data["S_K2"], "s-", color="#1f5aa6", linewidth=2.0, label=r"$S(\mathbf{K}_2)$")
    ax.set_xlabel(rf"${x_key} / J_{{\bigcirc}}$")
    ax.set_ylabel(r"$S(\mathbf{K})$")
    ax.set_title(r"(1/3, 1/3) Order Structure Factors $S(\mathbf{K}_1), S(\mathbf{K}_2)$")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    # 4. S(M1) & S(M2) (对应论文 Fig. 3(d,e) & Fig. S1)
    ax = axes[1, 1]
    ax.plot(x, scan_data["S_M1"], "o-", color="#ff7f0e", linewidth=2.0, label=r"$S(\mathbf{M}_1)$")
    ax.plot(x, scan_data["S_M2"], "s-", color="#9467bd", linewidth=2.0, label=r"$S(\mathbf{M}_2)$")
    ax.set_xlabel(rf"${x_key} / J_{{\bigcirc}}$")
    ax.set_ylabel(r"$S(\mathbf{M})$")
    ax.set_title(r"Disordered-Phase Diagnostics $S(\mathbf{M}_1), S(\mathbf{M}_2)$")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_momentum_point_spectrum(
    data: Dict,
    L1: int,
    k_index: Optional[int] = None,
    k_value: Optional[float] = None,
    save_path: Optional[str] = None,
    name: str = "Total_Channel",
):
    """绘制特定动量点的一维频谱 S(q_0, ω)。"""
    k_distances = data["k_distances"]
    omega_idx = data["omega_idx"]
    spectral_intensity = data["spectral_intensity"]
    k_tick_positions = data["k_tick_positions"]
    k_tick_labels = data["k_tick_labels"]

    if k_index is None:
        if k_value is None:
            k_index = int(np.argmin(np.abs(k_distances - k_tick_positions[0])))
        else:
            k_index = int(np.argmin(np.abs(k_distances - k_value)))
    k_val = k_distances[k_index]
    nearest_tick_idx = int(np.argmin(np.abs(np.asarray(k_tick_positions) - k_val)))
    k_label = k_tick_labels[nearest_tick_idx]

    spectrum_at_k = spectral_intensity[:, k_index]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(omega_idx, spectrum_at_k, "-", linewidth=2.0, color="#e74c3c")
    ax.fill_between(omega_idx, spectrum_at_k, alpha=0.25, color="#e74c3c")
    ax.set_xlabel(r"Frequency $\omega / J_{\bigcirc}$")
    ax.set_ylabel(r"$S(\mathbf{q}, \omega)$")
    ax.set_title(f"{name} Spectrum at q={k_label} (L={L1})")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig, ax
