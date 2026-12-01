"""Generates the extra figures used in the final report (beyond the
degree-distribution CCDF that degree_distribution.py already produces).

Static PNGs for a printed report: light surface, recessive grid, thin
marks, no dual axes (two measures -> two panels)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGURES_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "figures"))

EGOS = ["0", "107", "348", "414", "686", "698", "1684", "1912", "3437", "3980"]

# reference palette (light mode)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES_1 = "#257de0"   # blue
SERIES_2 = "#f47230"   # orange
SEQ = mcolors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
})


def _save(fig, name):
    out = os.path.join(FIGURES_DIR, name)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


def jaccard_vs_homogeneity_scatter():
    with open(os.path.join(RESULTS_DIR, "feature_interpretation.json")) as f:
        d = json.load(f)
    s = d["_summary"]

    J, H, EJ, EH, size = [], [], [], [], []
    for ego in EGOS:
        for e in d[ego]["per_circle"]:
            if "null" in e:
                J.append(e["jaccard"]); H.append(e["circle_top_features"][0]["homogeneity"])
                EJ.append(e["null"]["excess_jaccard"]); EH.append(e["null"]["excess_homogeneity"])
                size.append(e["circle_size"])
    size = np.array(size)
    norm = mcolors.LogNorm(vmin=size.min(), vmax=size.max())

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"wspace": 0.42})
    raw, exc = s["raw_jaccard_vs_raw_homogeneity"], s["excess_jaccard_vs_excess_homogeneity"]
    part_raw = s["raw_jaccard_vs_raw_homogeneity_partial_on_log_size"]
    panels = [
        (axes[0], J, H, "best-match Jaccard (raw)", "top-category homogeneity (raw)",
         f"(a) Raw: Spearman $\\rho$ = {raw['spearman_rho']:+.2f} (p = {raw['spearman_p']:.3f});\n"
         f"controlling for circle size: $\\rho$ = {part_raw['rho']:+.2f} (p = {part_raw['p']:.2f})"),
        (axes[1], EJ, EH, "excess Jaccard (vs. random same-size groups)",
         "excess homogeneity\n(vs. random same-size groups)",
         f"(b) Size- and base-rate-corrected:\nSpearman $\\rho$ = {exc['spearman_rho']:+.2f} (p = {exc['spearman_p']:.2f})"),
    ]
    for ax, x, y, xl, yl, title in panels:
        sc = ax.scatter(x, y, c=size, cmap=SEQ, norm=norm, s=22, edgecolors="white", linewidths=0.6)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, loc="left")
    axes[1].axhline(0, color="#9c9c9c", lw=0.8, zorder=0)
    axes[1].axvline(0, color="#9c9c9c", lw=0.8, zorder=0)
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("circle size (members, log scale)")
    cb.outline.set_visible(False)
    fig.suptitle(f"Circle feature homogeneity vs. structural match ({s['n_circle_pairs']} circles with $\\geq$3 members)",
                 x=0.02, ha="left", fontsize=10.5, y=1.03)
    _save(fig, "jaccard_vs_homogeneity.png")


def community_count_bar():
    with open(os.path.join(RESULTS_DIR, "community_detection.json")) as f:
        d = json.load(f)

    order = sorted(EGOS, key=lambda e: d[e]["stability"]["nmi_mean"])
    circles = [d[e]["n_circles"] for e in order]
    detected = [d[e]["n_detected_communities"] for e in order]
    nmi = [d[e]["stability"]["nmi_mean"] for e in order]
    sd = [d[e]["stability"]["nmi_sd"] for e in order]
    lo = [d[e]["stability"]["nmi_mean"] - d[e]["stability"]["nmi_min"] for e in order]
    hi = [d[e]["stability"]["nmi_max"] - d[e]["stability"]["nmi_mean"] for e in order]
    x = np.arange(len(order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"wspace": 0.25})
    w = 0.38
    ax1.bar(x - w / 2 - 0.01, circles, w, color=SERIES_1, label="ground-truth circles")
    ax1.bar(x + w / 2 + 0.01, detected, w, color=SERIES_2, label="Louvain communities ($\\gamma$=1)")
    ax1.set_xticks(x); ax1.set_xticklabels(order, rotation=45, ha="right")
    ax1.set_xlabel("ego (sorted by mean overlapping NMI, low to high)")
    ax1.set_ylabel("count"); ax1.legend(loc="upper left")
    ax1.set_title("(a) Circles vs. detected communities", loc="left")
    ax1.grid(axis="x", visible=False)

    ax2.errorbar(x, nmi, yerr=[lo, hi], fmt="none", ecolor="#9c9c9c", elinewidth=1, capsize=0)
    ax2.plot(x, nmi, "o", color=SERIES_1, ms=6, mec="white", mew=1)
    ax2.set_xticks(x); ax2.set_xticklabels(order, rotation=45, ha="right")
    ax2.set_xlabel("ego (same order)")
    ax2.set_ylabel("overlapping NMI (LFK)")
    ax2.set_ylim(0, 0.7)
    ax2.set_title(f"(b) Overlapping NMI: mean and range over {d[order[0]]['stability']['n_seeds']} seeds",
                  loc="left")
    _save(fig, "circles_vs_communities.png")


def resolution_sweep():
    with open(os.path.join(RESULTS_DIR, "community_detection.json")) as f:
        d = json.load(f)
    fig, axes = plt.subplots(2, 5, figsize=(9.2, 3.8), sharex=True, sharey=True)
    for ax, ego in zip(axes.flat, EGOS):
        sw = d[ego]["resolution_sweep"]
        g = [r["resolution"] for r in sw]
        nmi = [r["overlapping_nmi"] for r in sw]
        ax.plot(g, nmi, "-", color=SERIES_1, lw=2)
        ax.plot(g, nmi, "o", color=SERIES_1, ms=4.5, mec="white", mew=0.8)
        k1 = [r for r in sw if r["resolution"] == 1.0][0]
        ax.plot([1.0], [k1["overlapping_nmi"]], "o", color=TEXT, ms=4.5, mec="white", mew=0.8)
        ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5]); ax.set_xticklabels(["0.5", "1", "2", "5"])
        ax.minorticks_off()
        ax.set_title(f"ego {ego}  ({d[ego]['n_circles']} circles)", fontsize=8.5)
        ax.text(0.97, 0.95, f"{sw[0]['n_detected_communities']}$\\to${sw[-1]['n_detected_communities']} comm.\n($\\gamma$ 0.5$\\to$5)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=TEXT_2)
    for ax in axes[1]:
        ax.set_xlabel("resolution $\\gamma$")
    for ax in axes[:, 0]:
        ax.set_ylabel("overlapping NMI")
    axes[0, 0].set_ylim(0, 0.7)
    fig.suptitle("Louvain resolution sweep: finer partitions ($\\gamma$>1) rarely recover circles better "
                 "(dark dot = $\\gamma$=1)", x=0.02, ha="left", fontsize=10, y=1.02)
    fig.tight_layout()
    _save(fig, "resolution_sweep.png")


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    jaccard_vs_homogeneity_scatter()
    community_count_bar()
    resolution_sweep()
