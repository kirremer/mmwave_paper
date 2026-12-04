#!/usr/bin/env python3
"""Generate publication-ready IEEE TAES Discussion figures (.pdf, .png, .svg)
matching the exact DejaVu/Times serif typography and clean aesthetic of Figs. 7-9.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.8,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_STYLES = [
    ("PersonInWiFi3D_adapted", "Person-in-WiFi 3D (adapt.)", "#7F8C8D", "--", "v", 1.4),
    ("HRRadarPose_adapted", "HRRadarPose (adapt.)", "#6C5CE7", "-.", "d", 1.45),
    ("M0_RAPTR", "RAPTR (M0)", "#2874A6", "--", "s", 1.55),
    ("M1_DRS", "M1 (+DRS)", "#D68910", ":", "^", 1.5),
    ("M2_LongTemp", "M2 (+LongTemp)", "#0B6075", "-.", "P", 1.6),
    ("M4_Ours", "Ours (M4)", "#BA3C0B", "-", "o", 2.15),
]


def save_all_formats(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        out_path = fig_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=350 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def style_axis(ax: plt.Axes, sub_label: str, y_offset: float = -0.25) -> None:
    ax.grid(axis="y", color="#E2E5E9", linestyle="-", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(0.85)
    ax.text(
        0.5,
        y_offset,
        sub_label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10.2,
    )


def plot_fig_missing_robustness(exp34: dict, exp5: dict, fig_dir: Path) -> None:
    models = exp34["models"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
    plt.subplots_adjust(wspace=0.25, top=0.82, bottom=0.25)

    # (a) Contiguous missing duration D in {0, 1, 2, 3, 4, 6} frames
    ax = axes[0]
    x_a = [0, 1, 2, 3, 4, 6]
    keys_a = ["clean", "contig_outage_k1", "contig_outage_k2", "contig_outage_k3", "contig_outage_k4", "contig_outage_k6"]
    for mk, label, color, ls, marker, lw in MODEL_STYLES:
        y = [models[mk][k] for k in keys_a]
        z = 5 if mk == "M4_Ours" else 3
        ax.plot(x_a, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=z)
    ax.set_xticks(x_a)
    ax.set_xlabel("Contiguous Missing Frames $D$")
    ax.set_ylabel("MPJPE (cm)")
    ax.set_ylim(17.8, 35.8)
    style_axis(ax, "(a) Contiguous radar frame outage")

    # (b) Random packet drop rate p in {0%, 10%, 20%, 30%, 40%, 50%} under medium multipath (eta=0.50)
    ax = axes[1]
    x_b = [0, 10, 20, 30, 40, 50]
    keys_b = ["rand_drop_mp50_p10", "rand_drop_mp50_p20", "rand_drop_mp50_p30", "rand_drop_mp50_p40", "rand_drop_mp50_p50"]
    for mk, label, color, ls, marker, lw in MODEL_STYLES:
        p0_mp50 = exp5["models"][mk]["joint_breakdown"]["medium_0.50"]["overall_mpjpe_cm"]
        y = [p0_mp50] + [models[mk][k] for k in keys_b]
        z = 5 if mk == "M4_Ours" else 3
        ax.plot(x_b, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=z)
    ax.set_xticks(x_b)
    ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%"])
    ax.set_xlabel(r"Packet Drop Rate $p$ ($\eta = 0.50$)")
    ax.set_ylabel("MPJPE (cm)")
    ax.set_ylim(17.8, 34.5)
    style_axis(ax, "(b) Random packet drop in multipath")

    # (c) Single-view transient dropout k in {0, 1, 2} frames
    ax = axes[2]
    x_c = [0, 1, 2]
    keys_c = ["clean", "single_view_drop_k1", "single_view_drop_k2"]
    for mk, label, color, ls, marker, lw in MODEL_STYLES:
        y = [models[mk][k] for k in keys_c]
        z = 5 if mk == "M4_Ours" else 3
        ax.plot(x_c, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=z)
    ax.set_xticks(x_c)
    ax.set_xticklabels(["0 (Intact)", "1 Frame", "2 Frames"])
    ax.set_xlabel("Single-Radar Outage Duration")
    ax.set_ylabel("MPJPE (cm)")
    ax.set_ylim(16.5, 93.0)
    style_axis(ax, "(c) Single-view radar dropout")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=6, frameon=False, columnspacing=1.0, handlelength=2.1)
    save_all_formats(fig, fig_dir, "fig_missing_robustness")


def plot_fig_async_robustness(exp34: dict, exp5: dict, fig_dir: Path) -> None:
    models = exp34["models"]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.4))
    plt.subplots_adjust(wspace=0.26, top=0.79, bottom=0.27)

    # (a) Dual-radar inter-view clock skew dt in {0, 1, 2, 3, 4, 6} frames under multipath (eta=0.50)
    ax = axes[0]
    x_a = [0, 1, 2, 3, 4, 6]
    keys_a = ["skew_mp50_dt1", "skew_mp50_dt2", "skew_mp50_dt3", "skew_mp50_dt4", "skew_mp50_dt6"]
    for mk, label, color, ls, marker, lw in MODEL_STYLES:
        y0 = exp5["models"][mk]["joint_breakdown"]["medium_0.50"]["overall_mpjpe_cm"]
        y = [y0] + [models[mk][k] for k in keys_a]
        z = 5 if mk == "M4_Ours" else 3
        ax.plot(x_a, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=z)
    ax.set_xticks(x_a)
    ax.set_xlabel(r"Inter-Radar Clock Skew $\Delta t$ (frames, $\eta=0.50$)")
    ax.set_ylabel("MPJPE (cm)")
    ax.set_ylim(17.8, 34.0)
    style_axis(ax, "(a) Dual-radar inter-view clock skew", y_offset=-0.27)

    # (b) Conditional heterogeneous dual-radar sampling-rate sets under multipath (eta=0.50)
    ax = axes[1]
    x_b = [0, 1, 2, 3, 4]
    x_labels = ["Sync", "{1,2}", "{1..3}", "{1..4}", "{1..5}"]
    keys_b = ["rates_1_2_mp50", "rates_1_2_3_mp50", "rates_1_2_3_4_mp50", "rates_1_2_3_4_5_mp50"]
    for mk, label, color, ls, marker, lw in MODEL_STYLES:
        y0 = exp5["models"][mk]["joint_breakdown"]["medium_0.50"]["overall_mpjpe_cm"]
        y = [y0] + [models[mk][k] for k in keys_b]
        z = 5 if mk == "M4_Ours" else 3
        ax.plot(x_b, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.0, zorder=z)
    ax.set_xticks(x_b)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(r"Candidate Stride Set $\mathcal{S}$ ($\eta=0.50$)")
    ax.set_ylabel("MPJPE (cm)")
    ax.set_ylim(17.8, 34.0)
    style_axis(ax, "(b) Heterogeneous dual-radar sampling rates", y_offset=-0.27)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, columnspacing=1.1, handlelength=2.1)
    save_all_formats(fig, fig_dir, "fig_async_robustness")


def plot_fig_unseen_grid_multighost(exp5: dict, fig_dir: Path) -> None:
    delays = [2, 6, 10, 12, 16, 20]       # 0.5x to 1.67x max training delay (36-cell grid)
    etas = exp5["attenuations"]           # [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
    eta_strs = [f"{e:.2f}" for e in etas]

    def get_mat(mk: str) -> np.ndarray:
        g = exp5["models"][mk]["delay_attenuation_grid_mpjpe_cm"]
        return np.array([[g[str(d)][es] for es in eta_strs] for d in delays], dtype=np.float64)

    mat_raptr = get_mat("M0_RAPTR")
    mat_ours = get_mat("M4_Ours")

    fig = plt.figure(figsize=(12.0, 3.55))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.05, 1.05, 0.045, 0.16, 1.18], wspace=0.22, top=0.84, bottom=0.26)

    vmin, vmax = 18.5, 75.0
    cmap = "YlOrRd"

    for idx, (mat, mtitle, sub_lbl) in enumerate([
        (mat_raptr, f"RAPTR (M0) — Grid Mean: {mat_raptr.mean():.2f} cm", "(a) RAPTR Delay–Attenuation Surface"),
        (mat_ours, f"Ours (M4) — Grid Mean: {mat_ours.mean():.2f} cm", "(b) Ours Delay–Attenuation Surface"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        ax.set_xticks(range(len(etas)))
        ax.set_xticklabels([f"{e:.2f}" for e in etas])
        ax.set_yticks(range(len(delays)))
        ax.set_yticklabels([str(d) for d in delays])
        ax.set_xlabel(r"Echo Attenuation $\eta$")
        if idx == 0:
            ax.set_ylabel(r"Range Delay $d$ (bins)")
        ax.set_title(mtitle, fontsize=9.6, pad=6)

        for r in range(len(delays)):
            for c in range(len(etas)):
                val = mat[r, c]
                txt_color = "white" if val >= 46.0 else "#1B1B1B"
                ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=7.2, color=txt_color)

        rect = patches.Rectangle(
            (0.52, 0.52), 2.96, 2.96,
            linewidth=1.45, edgecolor="#0B6075", facecolor="none", linestyle="--", zorder=6
        )
        ax.add_patch(rect)
        ax.text(2.0, 2.50, "Seen Envelope", color="#0B6075", fontsize=6.8, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#0B6075", linewidth=0.5, alpha=0.88), zorder=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#222222")
            spine.set_linewidth(0.85)
        ax.text(0.5, -0.27, sub_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=10.2)

    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("MPJPE (cm)", fontsize=9.0, labelpad=4)
    cb.ax.tick_params(labelsize=8.0)

    spacer_ax = fig.add_subplot(gs[0, 3])
    spacer_ax.axis("off")

    ax_c = fig.add_subplot(gs[0, 4])
    x_k = [0, 1, 2, 3]
    k_keys = ["K0_clean", "K1_single_reflector", "K2_dual_reflectors", "K3_triple_reflectors"]
    for mk, label, color, ls, marker, lw in MODEL_STYLES:
        mg = exp5["models"][mk]["multi_reflector_scalability"]
        y = [mg[k]["overall_mpjpe_cm"] for k in k_keys]
        z = 5 if mk == "M4_Ours" else 3
        ax_c.plot(x_k, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.2, zorder=z)
    ax_c.set_xticks(x_k)
    ax_c.set_xticklabels(["$K=0$", "$K=1$", "$K=2$", "$K=3$"])
    ax_c.set_xlabel(r"Simultaneous Reflectors $K$")
    ax_c.set_ylabel("MPJPE (cm)")
    ax_c.set_ylim(17.5, 43.2)
    ax_c.set_title("Multi-Reflector Clutter", fontsize=9.6, pad=6)
    ax_c.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=1, handlelength=2.0, labelspacing=0.22)
    style_axis(ax_c, "(c) Multi-reflector scalability", y_offset=-0.27)

    save_all_formats(fig, fig_dir, "fig_unseen_grid_multighost")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp34", type=Path, required=True)
    parser.add_argument("--exp5", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    args = parser.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    exp34 = json.loads(args.exp34.read_text(encoding="utf-8"))
    exp5 = json.loads(args.exp5.read_text(encoding="utf-8"))
    plot_fig_missing_robustness(exp34, exp5, args.fig_dir)
    plot_fig_async_robustness(exp34, exp5, args.fig_dir)
    plot_fig_unseen_grid_multighost(exp5, args.fig_dir)
    print("FIGURES_GENERATED_SUCCESSFULLY")


if __name__ == "__main__":
    main()
