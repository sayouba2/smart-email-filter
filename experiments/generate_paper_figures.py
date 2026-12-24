"""Generate publication-grade English figures (PDF + 300 DPI PNG) from paper_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((RESULTS_DIR / "paper_results.json").read_text(encoding="utf-8"))
NPZ = np.load(RESULTS_DIR / "paper_plot_data.npz")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B3A5C"
TEAL = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7E57C2"
AMBER = "#E69F00"
SLATE = "#475569"
CRIMSON = "#B91C1C"


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def make_fig2_supervised() -> None:
    """Two-panel figure: (a) Inner validation k-sensitivity; (b) Holdout FPR vs FNR trade-off."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25), gridspec_kw={"wspace": 0.34})

    # Panel (a): k-sensitivity on leakage-free inner chronological validation
    ks = [row["k"] for row in DATA["inner_validation"]["knn_k_sensitivity"]["BoW"]]
    styles = [
        ("BoW", SLATE, "s", "--"),
        ("TF-IDF", TEAL, "^", "-."),
        ("Word2Vec", ORANGE, "o", "-"),
    ]
    for name, color, marker, ls in styles:
        vals = [100.0 * row["macro_f1"] for row in DATA["inner_validation"]["knn_k_sensitivity"][name]]
        ax1.plot(ks, vals, color=color, marker=marker, linestyle=ls, linewidth=1.6, markersize=4.5, label=f"KNN + {name}")

    svc_val = [r["macro_f1"] * 100.0 for r in DATA["inner_validation"]["linear_c_sensitivity"]["LinearSVC"] if r["C"] == 1.0][0]
    ax1.axhline(svc_val, color=GREEN, linestyle=":", linewidth=1.5, label=f"LinearSVC + TF-IDF ($C{{=}}1$, {svc_val:.2f}%)")
    ax1.axvline(5, color=NAVY, linestyle=":", linewidth=1.0, alpha=0.65)
    ax1.text(5.35, 98.08, "Operational $k = 5$", fontsize=6.9, color=NAVY, va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.9))

    ax1.set_title("(a) Inner Chronological Validation ($n = 9,704$)", fontsize=8.6, pad=7)
    ax1.set_xlabel("Number of nearest neighbors ($k$)")
    ax1.set_ylabel("Macro-F1 (%)")
    ax1.set_xticks(ks)
    ax1.set_ylim(92.4, 99.9)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.6)

    # Panel (b): Holdout operational trade-off: FPR (%) vs Missed Spam Rate / FNR (%)
    sup = DATA["supervised_holdout"]
    family_style = {
        "KNN": (ORANGE, "o", "KNN (5–21 s)"),
        "MNB": (TEAL, "s", "MNB (~0.01 s)"),
        "Linear-TFIDF": (GREEN, "D", "Linear + TF-IDF (<0.01 s)"),
        "Linear-W2V": (PURPLE, "v", "Linear + Word2Vec (<0.01 s)"),
    }
    model_meta = [
        ("KNN + BoW", "KNN", "KNN + BoW", (8, -2), False),
        ("KNN + TF-IDF", "KNN", "KNN + TF-IDF", (10, 0), False),
        ("KNN + Word2Vec", "KNN", "KNN + W2V", (-56, 6), True),
        ("KNN + Word2Vec (TF-IDF pooled)", "KNN", "KNN + W2V (TF-IDF)", (14, 4), True),
        ("MNB + BoW", "MNB", "MNB + BoW", (-22, 18), True),
        ("MNB + TF-IDF", "MNB", "MNB + TF-IDF", (10, 22), True),
        ("LogReg + Word2Vec", "Linear-W2V", "LogReg + W2V", (-76, -24), True),
        ("LinearSVC + Word2Vec", "Linear-W2V", "LinearSVC + W2V", (-86, 12), True),
        ("LogReg + TF-IDF", "Linear-TFIDF", "LogReg + TF-IDF", (10, 2), False),
        ("LinearSVC + TF-IDF", "Linear-TFIDF", "LinearSVC + TF-IDF", (6, -16), True),
    ]

    plotted_fams = set()
    for key, fam, short_lbl, (dx, dy), use_arrow in model_meta:
        m = sup[key]
        fpr = 100.0 * m["fpr"]
        fnr = 100.0 * m["fnr"]
        color, marker, fam_lbl = family_style[fam]
        lbl = fam_lbl if fam not in plotted_fams else None
        plotted_fams.add(fam)
        ax2.scatter(fpr, fnr, color=color, marker=marker, s=46, zorder=4, edgecolors="white", linewidths=0.6, label=lbl)
        ax2.annotate(
            short_lbl,
            (fpr, fnr),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.3,
            color="#0F172A",
            weight="bold" if key in {"LinearSVC + TF-IDF", "KNN + Word2Vec"} else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65) if use_arrow else None,
        )

    ax2.annotate(
        "Better",
        xy=(0.66, 0.25),
        xytext=(0.66, 1.35),
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0),
        fontsize=6.4,
        color=SLATE,
        ha="center",
    )
    ax2.set_title("(b) Holdout Error Trade-off ($n = 12,544$)", fontsize=8.6, pad=7)
    ax2.set_xlabel("False Positive Rate on Ham (%)")
    ax2.set_ylabel("Missed Spam Rate / FNR (%)")
    ax2.set_xlim(0.35, 4.75)
    ax2.set_ylim(-0.95, 9.6)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=5.9, columnspacing=0.8, handletextpad=0.3)

    save_both(fig, "fig2_supervised_tradeoff")


def make_fig3_confusion() -> None:
    """Four-panel confusion matrices in English comparing key representations and linear baseline."""
    sup = DATA["supervised_holdout"]
    keys = [
        ("KNN + BoW", "KNN + BoW\n(Macro-F1: 94.30%)"),
        ("KNN + TF-IDF", "KNN + TF-IDF\n(Macro-F1: 95.60%)"),
        ("KNN + Word2Vec", "KNN + Word2Vec\n(Macro-F1: 98.02%)"),
        ("LinearSVC + TF-IDF", "LinearSVC + TF-IDF\n(Macro-F1: 99.18%)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.08), gridspec_kw={"wspace": 0.16})

    vmax = 7832
    for idx, (ax, (key, title)) in enumerate(zip(axes, keys)):
        m = sup[key]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row_pct = mat / mat.sum(axis=1, keepdims=True) * 100.0
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax, aspect="equal")
        ax.set_title(title, fontsize=7.8, pad=5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Ham", "Spam"], fontsize=7.5)
        ax.set_yticks([0, 1])
        if idx == 0:
            ax.set_yticklabels(["Ham", "Spam"], fontsize=7.5)
            ax.set_ylabel("True class", fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Predicted", fontsize=7.6)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#94A3B8")
            spine.set_linewidth(0.6)

        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                pct = row_pct[r, c]
                txt_color = "white" if val > vmax * 0.52 else "#0F172A"
                ax.text(
                    c, r, f"{val:,}\n({pct:.1f}%)",
                    ha="center", va="center", fontsize=6.8,
                    color=txt_color, fontweight="bold" if r == c else "normal",
                )

    cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02)
    cbar.ax.tick_params(labelsize=6.8)
    cbar.set_label("Messages", fontsize=7.5)
    save_both(fig, "fig3_confusion_matrices")


def make_fig4_selective_triage() -> None:
    """Two-panel selective classification operating curves on the 12,544 real holdout emails."""
    knn_rows = DATA["selective_triage_holdout"]["knn_word2vec"]
    svc_rows = DATA["selective_triage_holdout"]["linear_svc_tfidf"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.42})

    # Panel (a): Selective Automated Error Rate (%) vs Automation Coverage (%)
    knn_cov = [100.0 * r["coverage"] for r in knn_rows]
    knn_err = [100.0 * r["auto_error_rate"] for r in knn_rows]

    svc_sub = [r for r in svc_rows if r["coverage"] >= 0.90]
    svc_cov = [100.0 * r["coverage"] for r in svc_sub]
    svc_err = [100.0 * r["auto_error_rate"] for r in svc_sub]

    ax1.plot(knn_cov, knn_err, color=ORANGE, marker="o", linewidth=1.7, markersize=4.8, label="TriageKNN (Word2Vec)")
    ax1.plot(svc_cov, svc_err, color=GREEN, marker="D", linestyle="--", linewidth=1.6, markersize=4.5, label="LinearSVC + TF-IDF (margin)")

    annotations = [
        (0, "Binary (100%, 1.87%)", (8, 7), False),
        (2, "Prod. ≥4/5\n(97.0%, 1.11%)", (10, 18), True),
        (3, "Unan. 5/5\n(93.7%, 0.69%)", (-10, 20), True),
        (6, "5/5 + d≤0.12\n(92.3%, 0.56%)", (-54, -22), True),
    ]
    for idx, text, offset, use_arr in annotations:
        ax1.annotate(
            text,
            (knn_cov[idx], knn_err[idx]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.2,
            color="#7C2D12",
            arrowprops=dict(arrowstyle="-", color="#C2410C", lw=0.6) if use_arr else None,
        )

    ax1.annotate(
        "SVC |m|≥0.50\n(95.9%, 0.21%)",
        (svc_cov[3], svc_err[3]),
        xytext=(-42, 22),
        textcoords="offset points",
        fontsize=6.2,
        color="#14532D",
        arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.6),
    )

    ax1.set_title("(a) Risk–Coverage Curve (Holdout)", fontsize=8.6, pad=7)
    ax1.set_xlabel("Automated Decision Coverage (%)")
    ax1.set_ylabel("Automated Error Rate (%)")
    ax1.set_xlim(90.4, 100.6)
    ax1.set_ylim(0.0, 2.55)
    ax1.invert_xaxis()
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.6)

    # Panel (b): TriageKNN error reduction & review workload bar chart
    sel_indices = [0, 1, 2, 3, 5, 6]
    short_labels = ["Binary\n(0.0%)", "Cov.\n(0.8%)", "Prod.\n(3.0%)", "5/5\n(6.3%)", "d≤0.2\n(6.4%)", "d≤0.12\n(7.7%)"]
    x = np.arange(len(sel_indices))
    fps = [knn_rows[i]["auto_fp"] for i in sel_indices]
    fns = [knn_rows[i]["auto_fn"] for i in sel_indices]
    cap = [100.0 * knn_rows[i]["error_capture_rate"] for i in sel_indices]

    ax2.bar(x, fps, width=0.56, color=CRIMSON, alpha=0.88, label="Auto FP (ham flagged)")
    ax2.bar(x, fns, width=0.56, bottom=fps, color=AMBER, alpha=0.90, label="Auto FN (missed spam)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=6.6)
    ax2.set_ylabel("Automated Errors (count)")
    ax2.set_xlabel("TriageKNN Policy (Review Workload %)")
    ax2.set_ylim(0, 315)
    ax2.set_title("(b) Error Reduction vs. Intercepted Share", fontsize=8.6, pad=7)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_visible(True)
    ax2b.spines["right"].set_color(NAVY)
    ax2b.grid(False)
    ax2b.plot(x, cap, color=NAVY, marker="s", linewidth=1.5, markersize=4.4, label="Binary errors intercepted (%)")
    ax2b.set_ylabel("Errors Intercepted (%)", color=NAVY)
    ax2b.tick_params(axis="y", colors=NAVY)
    ax2b.set_ylim(0, 108)

    offsets = {1: 4.5, 2: 5.0, 3: 5.0, 4: 5.0, 5: 5.0}
    for xi, ci in zip(x[1:], cap[1:]):
        ax2b.text(xi, ci + offsets[int(xi)], f"{ci:.1f}%", ha="center", va="bottom", fontsize=6.3, color=NAVY, fontweight="bold")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.2)

    save_both(fig, "fig4_selective_triage")


def make_fig5_clustering() -> None:
    """2x3 English clustering projection comparing TF-IDF+SVD (64D) vs Word2Vec (64D)."""
    is_spam = NPZ["sample_is_spam"].astype(bool)
    spaces = [
        ("TF-IDF + SVD (64D)", NPZ["pca_svd"], NPZ["pca_svd_var"], NPZ["km_svd"], NPZ["ward_svd"]),
        ("Word2Vec (64D)", NPZ["pca_w2v"], NPZ["pca_w2v_var"], NPZ["km_w2v"], NPZ["ward_w2v"]),
    ]
    cinfo = DATA["clustering"]["spaces"]

    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.0), gridspec_kw={"wspace": 0.28, "hspace": 0.50})

    for row_idx, (space_name, coords, var_r, km_lbl, wd_lbl) in enumerate(spaces):
        pc1, pc2 = coords[:, 0], coords[:, 1]
        v1, v2 = 100.0 * float(var_r[0]), 100.0 * float(var_r[1])
        km_m = cinfo[space_name]["k2"]["K-means"]
        wd_m = cinfo[space_name]["k2"]["Ward"]
        lbl_a = "a" if row_idx == 0 else "d"
        lbl_b = "b" if row_idx == 0 else "e"
        lbl_c = "c" if row_idx == 0 else "f"

        # Col 0: Reference labels
        ax = axes[row_idx, 0]
        ax.scatter(pc1[~is_spam], pc2[~is_spam], s=4, alpha=0.45, c=TEAL, edgecolors="none", label="Ham (legitimate)", rasterized=True)
        ax.scatter(pc1[is_spam], pc2[is_spam], s=4, alpha=0.40, c=ORANGE, edgecolors="none", label="Spam", rasterized=True)
        ax.set_title(f"({lbl_a}) {space_name}\nReference Classes", fontsize=7.8, pad=5)
        ax.set_ylabel(f"PC2 ({v2:.1f}%)", fontsize=7.6)
        ax.set_xlabel(f"PC1 ({v1:.1f}%)", fontsize=7.6)
        ax.legend(loc="upper left" if row_idx == 0 else "lower left", markerscale=2.5, frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.3)

        # Col 1: K-means
        ax = axes[row_idx, 1]
        for cid, col, lbl in [(0, GREEN, "Cluster 0"), (1, PURPLE, "Cluster 1")]:
            m = (km_lbl == cid)
            ax.scatter(pc1[m], pc2[m], s=4, alpha=0.42, c=col, edgecolors="none", label=lbl, rasterized=True)
        ax.set_title(
            f"({lbl_b}) K-means ($k{{=}}2$)\nARI = {km_m['ari']:.3f}, Sil = {km_m['silhouette']:.3f}",
            fontsize=7.8, pad=5,
        )
        ax.set_xlabel(f"PC1 ({v1:.1f}%)", fontsize=7.6)
        ax.legend(loc="upper left" if row_idx == 0 else "lower left", markerscale=2.5, frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.3)

        # Col 2: Ward
        ax = axes[row_idx, 2]
        for cid, col, lbl in [(0, PURPLE, "Cluster 0"), (1, GREEN, "Cluster 1")]:
            m = (wd_lbl == cid)
            ax.scatter(pc1[m], pc2[m], s=4, alpha=0.42, c=col, edgecolors="none", label=lbl, rasterized=True)
        ax.set_title(
            f"({lbl_c}) Ward ($k{{=}}2$)\nARI = {wd_m['ari']:.3f}, NMI = {wd_m['nmi']:.3f}",
            fontsize=7.8, pad=5,
        )
        ax.set_xlabel(f"PC1 ({v1:.1f}%)", fontsize=7.6)
        ax.legend(loc="upper left" if row_idx == 0 else "lower left", markerscale=2.5, frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.3)

        if row_idx == 0:
            pure = (wd_lbl == 1)
            cx, cy = float(np.median(pc1[pure])), float(np.median(pc2[pure]))
            ax.annotate(
                "472 pure ham\n(R-help list)",
                xy=(cx - 0.04, cy - 0.03),
                xytext=(-0.48, 0.31),
                fontsize=6.4,
                fontweight="bold",
                color="#065F46",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#6EE7B7", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.85),
            )

    save_both(fig, "fig5_clustering_comparison")


if __name__ == "__main__":
    make_fig2_supervised()
    make_fig3_confusion()
    make_fig4_selective_triage()
    make_fig5_clustering()
    print("All matplotlib figures regenerated cleanly.")
