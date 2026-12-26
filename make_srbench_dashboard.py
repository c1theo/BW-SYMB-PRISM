"""
Publication-grade 300-DPI 4-panel dashboard for BW-SYMB-PRISM on Official UPenn SRBench.
Reads verbatim from results/srbench_prism_summary.json and official_srbench/official_leaderboard_summary.json.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SUM_PATH = os.path.join(ROOT, "results", "srbench_prism_summary.json")
OFF_PATH = os.path.join(ROOT, "official_srbench", "official_leaderboard_summary.json")
OUT_PNG = os.path.join(ROOT, "results", "srbench_prism_dashboard.png")


def main() -> None:
    summ = json.load(open(SUM_PATH, "r", encoding="utf-8"))
    off = json.load(open(OFF_PATH, "r", encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "BW-SYMB-PRISM v2 on Official UPenn SRBench (133 Equations x 3 Seeds = 1,596 Core Runs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Exact Symbolic Recovery (%) across ALL 4 Official Noise Levels (All 133 Equations)
    ax = axes[0, 0]
    noises = ["0.0", "0.001", "0.01", "0.1"]
    x = np.arange(len(noises))
    prism_all = [summ["prism_vs_official_srbench"]["ALL_133"][nl]["sym_recovery_pct"] for nl in noises]
    prism_std = [summ["prism_vs_official_srbench"]["ALL_133"][nl].get("sym_recovery_std_pct", 0.0) for nl in noises]

    def get_off(alg: str, grp: str = "ALL_133") -> list[float]:
        vals = []
        for nl in noises:
            rows = {r["algorithm"]: r["sym_pct"] for r in off[grp][nl]}
            vals.append(float(rows.get(alg, 0.0)))
        return vals

    ax.errorbar(
        x,
        prism_all,
        yerr=prism_std,
        marker="o",
        linewidth=2.8,
        markersize=7,
        capsize=4,
        color="#0B5ED7",
        label="BW-SYMB-PRISM v2 (Ours, 3-seed)",
    )
    ax.plot(x, get_off("AIFeynman"), marker="s", linewidth=2.0, linestyle="--", color="#D9534F", label="AIFeynman (8.1 hr)")
    ax.plot(x, get_off("AFP_FE"), marker="^", linewidth=1.8, linestyle="-.", color="#F0AD4E", label="AFP_FE (8.0 hr)")
    ax.plot(x, get_off("GP-GOMEA"), marker="D", linewidth=1.8, linestyle=":", color="#5CB85C", label="GP-GOMEA (31 min)")
    ax.plot(x, get_off("DSR"), marker="v", linewidth=1.8, linestyle="--", color="#7B2CBF", label="DSR (11 min)")
    ax.plot(x, get_off("Operon"), marker="x", linewidth=1.6, linestyle=":", color="#6C757D", label="Operon (34 min)")
    for xi, yi, si in zip(x, prism_all, prism_std):
        ax.annotate(f"{yi:.1f}%", (xi, yi + si), textcoords="offset points", xytext=(0, 6), ha="center", fontweight="bold", color="#0B5ED7", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"noise={nl}" for nl in noises])
    ax.set_ylabel("Exact Symbolic Recovery Rate (%)")
    ax.set_ylim(0, max(prism_all) + 18)
    ax.set_title("A. Noise-Robust Symbolic Recovery (All 133 Equations, 4/4 #1)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)

    # Panel B: Feynman (119) vs Strogatz (14) Symbolic Recovery at noise=0.0
    ax = axes[0, 1]
    algs_cmp = ["BW-SYMB-PRISM", "AIFeynman", "GP-GOMEA", "AFP_FE", "DSR", "Operon"]
    fey_vals = [summ["prism_vs_official_srbench"]["FEYNMAN"]["0.0"]["sym_recovery_pct"]]
    str_vals = [summ["prism_vs_official_srbench"]["STROGATZ"]["0.0"]["sym_recovery_pct"]]
    f_map = {r["algorithm"]: r["sym_pct"] for r in off["FEYNMAN"]["0.0"]}
    s_map = {r["algorithm"]: r["sym_pct"] for r in off["STROGATZ"]["0.0"]}
    for a in algs_cmp[1:]:
        fey_vals.append(float(f_map.get(a, 0.0)))
        str_vals.append(float(s_map.get(a, 0.0)))

    xb = np.arange(len(algs_cmp))
    w = 0.36
    b1 = ax.bar(xb - w / 2, fey_vals, width=w, color="#0B5ED7", label="Feynman Physics (119)")
    b2 = ax.bar(xb + w / 2, str_vals, width=w, color="#198754", label="Strogatz ODEs (14)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(algs_cmp, rotation=15, ha="right")
    ax.set_ylabel("Exact Symbolic Recovery Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("B. Feynman (119) vs Strogatz (14) at Noise = 0.0")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Pareto Frontier (Recovery Rate vs Log10 Median Wall-Clock Seconds, All 133, noise=0.0)
    ax = axes[1, 0]
    pts = [
        (
            "BW-SYMB-PRISM",
            summ["prism_vs_official_srbench"]["ALL_133"]["0.0"]["median_fit_sec"],
            summ["prism_vs_official_srbench"]["ALL_133"]["0.0"]["sym_recovery_pct"],
            "#0B5ED7",
            140,
            (8, -12),
        )
    ]
    offsets = {
        "AIFeynman": (-65, -4),
        "GP-GOMEA": (-22, 9),
        "AFP_FE": (-55, -14),
        "DSR": (-10, 9),
        "Operon": (9, -4),
        "ITEA": (-15, 9),
        "gplearn": (-46, -12),
        "EPLEX": (-18, -13),
    }
    for r in off["ALL_133"]["0.0"]:
        alg = r["algorithm"]
        if alg in offsets:
            pts.append((alg, float(r["med_sec"]), float(r["sym_pct"]), "#6C757D", 65, offsets[alg]))
    for name, sec, rec, col, sz, off_xy in pts:
        ax.scatter(sec, rec, s=sz, color=col, edgecolors="black", linewidths=0.7, zorder=4 if name == "BW-SYMB-PRISM" else 3)
        ax.annotate(
            name,
            (sec, rec),
            xytext=off_xy,
            textcoords="offset points",
            fontsize=8,
            fontweight="bold" if name == "BW-SYMB-PRISM" else "normal",
            color=col,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Median Fit Time per Equation (seconds, log scale)")
    ax.set_ylabel("Exact Symbolic Recovery Rate (%)")
    ax.set_ylim(0, max(prism_all) + 16)
    ax.set_title("C. Speed-Accuracy Pareto Frontier (All 133, Noise = 0.0)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    # Panel D: Controlled Component Ablations (All 133 Equations, Noise = 0.0)
    ax = axes[1, 1]
    abl_keys = ["BW_SYMB_PRISM", "Abl_NoFactorChain", "Abl_NoPowerLaw", "Abl_NoRationalIV", "Abl_NoCompositionalUnwrap"]
    abl_lbls = ["Full PRISM v2", "No FactorChain", "No PowerLaw", "No RationalIV", "No CompUnwrap"]
    v0 = [summ["component_ablations"]["0.0"][k]["sym_recovery_pct"] for k in abl_keys]
    r0 = [summ["component_ablations"]["0.0"][k]["r2_gt_999_pct"] for k in abl_keys]
    xd = np.arange(len(abl_keys))
    d1 = ax.bar(xd - w / 2, v0, width=w, color="#0B5ED7", label="Exact Symbolic Recovery (%)")
    d2 = ax.bar(xd + w / 2, r0, width=w, color="#FD7E14", label="R^2 > 0.999 Accuracy (%)")
    for bars in (d1, d2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xd)
    ax.set_xticklabels(abl_lbls, rotation=15, ha="right")
    ax.set_ylabel("Percentage of All 133 Equations (%)")
    ax.set_ylim(0, max(max(v0), max(r0)) + 16)
    ax.set_title("D. Component Ablations Across All 133 Equations (Noise = 0.0)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.95])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {OUT_PNG}")


if __name__ == "__main__":
    main()
