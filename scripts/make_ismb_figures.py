"""Generate publication-quality vector PDF figures for the ISMB/ECCB 2027 Bioinformatics
manuscript (paper-ismb2027/figures/fig1..fig4.pdf) directly from verified JSON outputs (v1.3.0).

Design principles:
  - Unified visual grammar: Okabe-Ito colorblind-safe palette, clean sans-serif typography,
    aligned multi-panel grids, zero chartjunk, zero overlapping labels, exact asymmetric
    full-graph Complex Portal component-cluster 95% CIs.
  - Every figure is sized for OUP Bioinformatics two-column (7.0-7.2 in) layout at 300 DPI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))
from ckg_perturb.config import get_paths

PATHS = get_paths()
CONF_DIR = PATHS.results_dir / "confirmatory"
FIG_DIR = PATHS.paper_ckg_dir / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_DARK = "#222222"
C_GRAY = "#7F7F7F"
C_LGRAY = "#D9D9D9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MAIN_DS = [
    ("replogle_k562_essential", "K562\n(seed 1)"),
    ("replogle_rpe1_essential", "RPE1\n(seed 1)"),
    ("nadig_hepg2", "HepG2\n(fold 0)"),
    ("nadig_jurkat", "Jurkat\n(fold 0)"),
    ("replogle_k562_gwps", "GWPS\n(fold 0)"),
    ("orion_hek293t", "HEK*\n(4,297)"),
    ("orion_hct116", "HCT*\n(8,987)"),
]
DS_COMPACT = {
    "replogle_k562_essential": "K562",
    "replogle_rpe1_essential": "RPE1",
    "nadig_hepg2": "HepG2",
    "nadig_jurkat": "Jurkat",
    "replogle_k562_gwps": "GWPS",
    "replogle_k562_gwps_cpx_ood": "OOD",
    "orion_hek293t": "HEK*",
    "orion_hct116": "HCT*",
}


def make_fig1_method():
    """Figure 1: Tested GO-Plus logical-definition example and two-block / multi-source kernel workflow."""
    fig = plt.figure(figsize=(7.15, 3.35))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.98, 1.24], hspace=0.22)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    for ax, ymax in ((axA, 3.55), (axB, 4.45)):
        ax.set_xlim(0, 14.2)
        ax.set_ylim(0, ymax)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#F5F7FA", ec=C_DARK, lw=0.9, ls="-", fs=6.5, bold=False, tc=C_DARK, ha="center"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2,
        )
        ax.add_patch(p)
        tx = x + w / 2 if ha == "center" else x + 0.16
        ax.text(
            tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.18, zorder=3,
        )

    def arrow(ax, x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.05, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.5",
            color=color, linestyle=ls, linewidth=lw, zorder=4,
        )
        ax.add_patch(arr)

    # Panel A
    axA.text(0.0, 3.45, "a   Tested GO-Plus OWL logical-definition hypothesis: linking assembly factors to ribosomal subunits",
             fontsize=7.7, fontweight="bold", color=C_DARK, va="top")

    box(axA, 0.10, 2.22, 2.75, 0.78, "BOP1 (PeBoW assembly)\nNMD3, LSG1 (no complex)", fc="#FFF3E6", ec=C_ORANGE, bold=True, fs=5.9)
    box(axA, 0.10, 0.44, 2.75, 0.78, "RPL5, RPL11\n(60S structural subunits)", fc="#E6F2FA", ec=C_BLUE, bold=True, fs=6.0)

    box(axA, 3.50, 2.22, 3.85, 0.78, "GO:0000027 (ribosomal LSU assembly)\nGO:0000055 / 0000054 (subunit export)", fc="#FFFFFF", ec=C_GRAY, fs=5.8)
    box(axA, 3.50, 0.44, 3.85, 0.78, "GO:0015934 (large ribosomal subunit)\nGO:0044391 (ribosomal subunit)", fc="#E6F2FA", ec=C_BLUE, lw=1.1, bold=True, fs=5.8)

    axA.plot([3.60, 7.25], [1.71, 1.71], color=C_GRAY, ls=":", lw=0.9)
    axA.text(5.42, 1.80, "go.obo lacks intersection_of links for these terms", ha="center", va="bottom",
             fontsize=5.7, color=C_GRAY, style="italic")

    arrow(axA, 2.94, 2.61, 3.41, 2.61, color=C_ORANGE)
    arrow(axA, 2.94, 0.83, 3.41, 0.83, color=C_BLUE)

    box(axA, 7.95, 1.04, 3.30, 1.96,
        "GO-Plus OWL EquivalentClasses\n(21,280 defined GO classes;\n+11,402 beyond go.obo)\n\nRO:0002588  results in assembly of\nRO:0004009  has primary input",
        fc="#E6F7F1", ec=C_TEAL, lw=1.0, fs=5.75)

    box(axA, 11.80, 0.44, 2.30, 2.56,
        "Shared Subunit\nFeature Node\n\nBOP1, NMD3,\nLSG1, RPL5,\nRPL11 align\non subunit\nclass node",
        fc="#E6F2FA", ec=C_BLUE, lw=1.0, fs=6.0, bold=True)

    arrow(axA, 7.43, 2.61, 7.86, 2.32, color=C_TEAL, lw=1.15)
    arrow(axA, 7.86, 1.34, 7.43, 0.90, color=C_TEAL, lw=1.15)
    arrow(axA, 11.34, 2.02, 11.71, 2.02, color=C_BLUE, lw=1.15)
    axA.text(0.10, 0.04, "Verified in go-plus-2025-10-10-elk.json vs go.obo 2025-10-10 (9,878 intra-GO definitions in go.obo; 9,244 external-filler definitions in GO-Plus).",
             fontsize=5.5, color=C_GRAY)

    # Panel B
    axB.text(0.0, 4.38, "b   Core two-block complex separation (Complex Portal | flat GO), tested extensions, and multi-source Tier-MKL",
             fontsize=7.7, fontweight="bold", color=C_DARK, va="top")

    box(axB, 0.10, 2.36, 3.45, 1.54,
        "Core 2-Block Partition\n"
        "1. Complex Portal subunits\n"
        "   (2,229 curated complexes)\n"
        "2. Flat GO / GO-Plus annotations\n"
        "   (train df 2..250, IDF weighted)",
        fc="#E6F2FA", ec=C_BLUE, lw=1.25, fs=5.85, ha="left", bold=False)

    box(axB, 0.10, 0.54, 3.45, 1.50,
        "Tested 7-Block Extension (CKG-Pert)\n"
        "Splits GO into direct, part_of,\n"
        "is_a, sharp bridges, 1-hop reg.,\n"
        "and external fillers (ChEBI/PR)",
        fc="#FAFAFA", ec=C_GRAY, lw=0.9, ls="--", fs=5.7, ha="left", tc=C_DARK)

    box(axB, 4.05, 2.36, 3.20, 1.54,
        "Feature Weighting\n"
        "Core: $\\mathrm{idf}_j^2$ cosine kernel\n"
        "Tested extension (Eq. 1):\n"
        "residual agreement\n"
        "$w_j = \\max(0, a_j)\\cdot\\mathrm{idf}_j^2$",
        fc="#E6F7F1", ec=C_TEAL, lw=1.0, fs=5.75)

    box(axB, 4.05, 0.54, 3.20, 1.50,
        "Pruned on development splits\n"
        "Readout smoothing, hard $-1$\n"
        "reg. sign flip, cosine renorm.,\n"
        "OmniPath signaling (weight 0)",
        fc="#FAFAFA", ec=C_GRAY, lw=0.8, fs=5.65, tc=C_GRAY)

    box(axB, 7.80, 2.36, 6.30, 1.54,
        "Standalone Exact Inner-CV MKL-KRR + On-Target Shift\n"
        "Scale-normalized MKL $K_{\\mathrm{comb}} = (\\Sigma_b \\gamma_b K_b) / (\\Sigma_b \\gamma_b)$\n"
        "Closed-form Cholesky MSE selection + training-median on-target shift",
        fc="#E6F2FA", ec=C_BLUE, lw=1.2, fs=5.8)

    box(axB, 7.80, 0.54, 6.30, 1.50,
        "Multi-Source Integration & Upstream Baseline Validation\n"
        "• PRESAGE F40 Tier-MKL (6 source tiers) + Complex Portal block\n"
        "• Official upstream parity: ArcInstitute/PIE & Genentech/PRESAGE\n"
        "• Local plug-in sensitivity tests: GATPool, TxPert, PertAdapt",
        fc="#FFF3E6", ec=C_ORANGE, lw=1.05, fs=5.6, ha="left")

    arrow(axB, 3.63, 3.13, 3.96, 3.13, color=C_BLUE, lw=1.2)
    arrow(axB, 3.63, 1.32, 3.96, 2.75, color=C_GRAY, ls="--", lw=0.9)
    arrow(axB, 7.34, 3.13, 7.71, 3.13, color=C_BLUE, lw=1.2)
    arrow(axB, 7.34, 2.65, 7.71, 1.48, color=C_ORANGE, lw=1.15)
    axB.text(0.10, 0.04, "All frequency filters, Eq. (1) weights, MKL weights, and ridge penalties fit solely inside training folds; Nadig and Orion (HEK/HCT) use pre-2024 GO-Plus and GAF.",
             fontsize=5.45, color=C_GRAY)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    out = FIG_DIR / "fig1_method.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_sota(master: dict, slice_key: str = "untouched"):
    """Figure 2: Benchmark across 5 fold-0/seed-1 splits + prospective HEK293T* & HCT116* (matched +shift)."""
    summary = master["summary"]
    present = [(ds, lbl) for ds, lbl in MAIN_DS if ds in summary]
    fig, axes = plt.subplots(1, len(present), figsize=(7.25, 2.72), sharey=True)

    model_specs = [
        ("shuffled_ckg", "Shuffled CKG", C_GRAY),
        ("lpm_selftrained_exact_selfDO", "LPM two-sided (+shift)", C_GOLD),
        ("genepert_ridge_selfDO", "GenePert (+shift)", "#CC8800"),
        ("go_lsa_svd_krr_selfDO", "GO-Plus SVD-128 (+shift)", "#88BBDD"),
        ("untyped_go_krr_selfDO", "Untyped GO (+shift)", C_SKY),
        ("flat_concat_vi_selfDO", "Flat concat (+shift)", "#7799AA"),
        ("random_7group_mkl_vi_selfDO", "Random 7-grp (+shift)", "#AA9944"),
        ("cpx_vs_rest_2block_vi_selfDO", "Complex | GO 2-blk (+shift)", C_BLUE),
        ("ckg_pert", "CKG-Pert 7-blk (+shift)", "#336699"),
        ("TxPert_GO_untyped_selfDO", "TxPert$\\ddagger$ GO (+shift)", C_PURPLE),
        ("PertAdapt_GO_untyped_selfDO", "PertAdapt$\\ddagger$ GO (+shift)", "#882255"),
        ("NN_PRESAGE_Full_40_selfDO", "PRESAGE GAT$\\ddagger$ F40 (+shift)", C_ORANGE),
        ("KRR_PRESAGE_Knowledge_35_selfDO", "PRESAGE KRR K35 (+shift)", "#CC5500"),
        ("KRR_PRESAGE_Full_40_selfDO", "PRESAGE KRR F40 (+shift)", "#8C2D04"),
        ("KRR_PRESAGE_Full_40_plus_CKG_selfDO", "PRESAGE KRR F40 + CKG", "#228833"),
        ("KRR_PRESAGE_F40_TierMKL_selfDO", "PRESAGE F40 Tier-MKL", "#558844"),
        ("KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "F40 Tier-MKL + Cpx", C_TEAL),
    ]
    y_pos = np.arange(len(model_specs))

    for ax, (ds, ds_lbl) in zip(axes, present):
        dmap = summary.get(ds, {})
        vals, colors = [], []
        for mkey, _mlbl, col in model_specs:
            if mkey in dmap and dmap[mkey].get(slice_key):
                vals.append(dmap[mkey][slice_key]["r_sys"])
                colors.append(col)
            else:
                vals.append(np.nan)
                colors.append("#FFFFFF")

        valid_rounded = [round(v, 3) for v in vals if not np.isnan(v)]
        best_rounded = max(valid_rounded) if valid_rounded else np.nan
        vmax = np.nanmax([v for v in vals if not np.isnan(v)]) if any(not np.isnan(v) for v in vals) else 0.5
        xlim_hi = max(vmax * 1.54, 0.082)

        for yi, (v, col) in enumerate(zip(vals, colors)):
            if np.isnan(v):
                ax.text(0.03 * xlim_hi, yi, "n/a", va="center", ha="left", fontsize=4.8, color=C_GRAY, style="italic")
                continue
            is_best = round(v, 3) >= best_rounded - 1e-9
            ax.barh(yi, v, height=0.72, color=col, edgecolor=C_DARK if is_best else "none",
                    linewidth=0.7 if is_best else 0.0, zorder=3)
            tx = max(v, 0.0) + 0.025 * xlim_hi
            ax.text(tx, yi, f"{v:.3f}", va="center", ha="left", fontsize=4.8,
                    fontweight="bold" if is_best else "normal", color=C_DARK)

        if "cpx_vs_rest_2block_vi_selfDO" in dmap and dmap["cpx_vs_rest_2block_vi_selfDO"].get(slice_key):
            ax.axvline(dmap["cpx_vs_rest_2block_vi_selfDO"][slice_key]["r_sys"], color=C_BLUE, ls="--", lw=0.7, alpha=0.65, zorder=2)
        ax.set_title(ds_lbl, fontsize=6.5, pad=3.5)
        ax.set_xlabel("$r_{\\mathrm{sys}}$", fontsize=6.6)
        ax.set_xlim(min(0.0, np.nanmin([v for v in vals if not np.isnan(v)]) - 0.003), xlim_hi)
        ax.tick_params(axis="x", labelsize=5.7)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([ml for _, ml, _ in model_specs], fontsize=5.8)
    axes[0].invert_yaxis()

    plt.tight_layout(w_pad=0.35)
    out = FIG_DIR / "fig2_sota_benchmark.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_ablations_ood(master: dict):
    """Figure 3 across all 7 screens (+OOD in panel c):
    (a) Controlled ablations with exact asymmetric 95% full-graph component-cluster CIs,
    (b) Stratified 2-block Complex | flat GO minus PRESAGE KRR F40 (>=2 vs <2 complex mates),
    (c) Mean normalized 7-block MKL weight shares across all 8 screens."""
    summary = master["summary"]
    contrasts = master["contrasts_untouched"]
    ds_keys = [d for d, _ in MAIN_DS if d in summary]

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.40), gridspec_kw={"width_ratios": [1.26, 1.08, 1.02]})

    # Panel A: Controlled ablations
    ax = axes[0]
    abl_specs = [
        ("C2blk_vs_UntypedGODO_rsys", "2-blk vs GO", C_BLUE),
        ("C2blk_vs_FlatConcatDO_rsys", "2-blk vs Flat", C_TEAL),
        ("CKG_vs_2blkDO_rsys", "7-blk vs 2-blk", C_ORANGE),
        ("H2a_GOPlus_vs_NoLdef_rsys", "GO+ vs no-ldef", C_PURPLE),
    ]
    x = np.arange(len(ds_keys))
    w = 0.19
    ymin_seen, ymax_seen = -0.022, 0.068
    for idx, (ckey, clbl, col) in enumerate(abl_specs):
        info = contrasts.get(ckey, {}).get("per_dataset", {})
        deltas, lo_err, hi_err = [], [], []
        for d in ds_keys:
            r = info.get(d)
            if r is None:
                deltas.append(0.0); lo_err.append(0.0); hi_err.append(0.0)
            else:
                deltas.append(r["delta"])
                lo_err.append(max(0.0, r["delta"] - r["ci_lo"]))
                hi_err.append(max(0.0, r["ci_hi"] - r["delta"]))
                ymin_seen = min(ymin_seen, r["ci_lo"] - 0.005)
                ymax_seen = max(ymax_seen, r["ci_hi"] + 0.014)
        offs = x + (idx - 1.5) * w
        ax.bar(offs, deltas, width=w * 0.92, color=col, label=clbl, zorder=3)
        ax.errorbar(offs, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=0.62, capsize=1.2, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys], rotation=32, ha="right", fontsize=6.0)
    ax.set_ylabel("Paired $\\Delta r_{\\mathrm{sys}}$ (95% CI)")
    ax.set_ylim(ymin_seen, ymax_seen)
    ax.set_title("a  Controlled ablations", loc="left", fontsize=7.4, pad=4)
    ax.legend(frameon=False, fontsize=4.9, ncol=2, loc="upper right", columnspacing=0.4, handletextpad=0.3, handlelength=1.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Panel B: Stratified 2-block Complex | flat GO minus PRESAGE KRR F40 (+shift)
    ax = axes[1]
    strata_specs = [
        ("C2blk_vs_F40DO_hasCPX", "$\\geq$2 complex mates", C_BLUE),
        ("C2blk_vs_F40DO_noCPX", "$<$2 complex mates", C_ORANGE),
    ]
    w2 = 0.34
    y2_min, y2_max = -0.075, 0.145
    for idx, (ckey, slbl, col) in enumerate(strata_specs):
        info = contrasts.get(ckey, {}).get("per_dataset", {})
        deltas, lo_err, hi_err = [], [], []
        for d in ds_keys:
            r = info.get(d)
            if r is None:
                deltas.append(0.0); lo_err.append(0.0); hi_err.append(0.0)
            else:
                deltas.append(r["delta"])
                lo_err.append(max(0.0, r["delta"] - r["ci_lo"]))
                hi_err.append(max(0.0, r["ci_hi"] - r["delta"]))
                y2_min = min(y2_min, r["ci_lo"] - 0.008)
                y2_max = max(y2_max, r["ci_hi"] + 0.015)
        offs = x + (idx - 0.5) * w2
        ax.bar(offs, deltas, width=w2 * 0.90, color=col, label=slbl, zorder=3)
        ax.errorbar(offs, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=0.65, capsize=1.3, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys], rotation=32, ha="right", fontsize=6.0)
    ax.set_ylabel("2-blk $-$ KRR F40 ($\\Delta r_{\\mathrm{sys}}$)")
    ax.set_ylim(y2_min, max(y2_max, 0.215))
    ax.set_title("b  Complex stratification", loc="left", fontsize=7.4, pad=4)
    ax.legend(frameon=False, fontsize=5.0, loc="upper left", handletextpad=0.35, handlelength=1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Panel C: Learned normalized MKL block weights across all 8 screens
    ax = axes[2]
    ds_keys_w = [
        d for d in [
            "replogle_k562_essential", "replogle_rpe1_essential", "nadig_hepg2", "nadig_jurkat",
            "replogle_k562_gwps", "replogle_k562_gwps_cpx_ood", "orion_hek293t", "orion_hct116",
        ]
        if d in summary
    ]
    blocks = [
        ("complex", "Complex Portal", C_BLUE),
        ("goplus_enriched_dir", "GO-Plus dir.", C_TEAL),
        ("part_of", "part_of/occurs", C_SKY),
        ("tax_go", "Taxon. is_a", C_GOLD),
        ("goplus_sharp_bridge", "Cross-branch br.", C_ORANGE),
        ("reg1_goplus_unsigned", "1-hop reg.", C_PURPLE),
        ("goplus_ext", "Ext. ChEBI/PR", C_GRAY),
    ]
    mat = np.zeros((len(ds_keys_w), len(blocks)))
    for di, d in enumerate(ds_keys_w):
        if d in ("orion_hek293t", "orion_hct116"):
            ctx = "hek293t" if d == "orion_hek293t" else "hct116"
            p = CONF_DIR / f"orion_prospective_{ctx}.json"
            if not p.exists():
                continue
            jd = json.loads(p.read_text())
            splits = jd["summary"]["ckg_pert"]["per_split"]
        else:
            p = CONF_DIR / f"ckg_confirmatory_{d}.json"
            if not p.exists():
                continue
            jd = json.loads(p.read_text())
            splits = jd["variants"]["ckg_pert"]["per_split"]
        w_avg = {b: 0.0 for b, _, _ in blocks}
        for sp in splits:
            wdict = sp.get("w", {})
            sw = sum(wdict.values()) or 1.0
            for b, _, _ in blocks:
                w_avg[b] += wdict.get(b, 0.0) / sw / len(splits)
        for bi, (b, _, _) in enumerate(blocks):
            mat[di, bi] = w_avg[b]

    bottom = np.zeros(len(ds_keys_w))
    x3 = np.arange(len(ds_keys_w))
    for bi, (b, blbl, col) in enumerate(blocks):
        ax.bar(x3, mat[:, bi], bottom=bottom, width=0.62, color=col, label=blbl, zorder=3)
        bottom += mat[:, bi]
    ax.set_xticks(x3)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys_w], rotation=34, ha="right", fontsize=5.7)
    ax.set_ylabel("MKL weight share")
    ax.set_ylim(0, 1.02)
    ax.set_title("c  MKL block weights", loc="left", fontsize=7.4, pad=4)
    ax.legend(frameon=False, fontsize=5.1, loc="center left", bbox_to_anchor=(1.01, 0.5), handletextpad=0.35)

    plt.tight_layout(w_pad=0.95)
    out = FIG_DIR / "fig3_ablations_ood.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig4_plugin_sota(master: dict, slice_key: str = "untouched"):
    """Figure 4: Leak-free factorial plug-in CKG results on the primary non-dev-overlapping slice."""
    summary = master["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.08, 1.15, 0.98]})

    ds5 = ["replogle_k562_essential", "replogle_rpe1_essential", "nadig_hepg2", "nadig_jurkat", "replogle_k562_gwps"]
    x = np.arange(len(ds5))

    ax = axes[0]
    tx_bars = [
        ("TxPert_Shuffled_CKG_selfDO", "Shuffled", C_LGRAY),
        ("TxPert_GO_untyped_selfDO", "GO", C_SKY),
        ("TxPert_CKG_only_selfDO", "CKG", C_BLUE),
        ("TxPert_MG_STRING_untypedGO_selfDO", "STR+GO", C_GOLD),
        ("TxPert_MG_STRING_CKG_selfDO", "STR+CKG", C_TEAL),
    ]
    w = 0.165
    for idx, (mkey, mlbl, col) in enumerate(tx_bars):
        vals = [summary.get(d, {}).get(mkey, {}).get(slice_key, {}).get("r_sys", np.nan) for d in ds5]
        ax.bar(x + (idx - 2.0) * w, vals, width=w * 0.92, color=col, label=mlbl, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds5], rotation=26, ha="right", fontsize=6.4)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(-0.01, 0.56)
    ax.set_title("a  TxPert (+shift)", loc="left", fontsize=7.6, pad=5)
    ax.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper right", columnspacing=0.45, handletextpad=0.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    ax = axes[1]
    tier_specs = [
        ("NN_PRESAGE_MSigDB_GO_selfDO", "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO", "MSigDB GO (8)", C_SKY, -0.22),
        ("NN_PRESAGE_Knowledge_35_selfDO", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "Knowledge (35)", C_ORANGE, 0.0),
        ("NN_PRESAGE_Full_40_selfDO", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "Full (40)", C_BLUE, +0.22),
    ]
    for base_k, up_k, tlbl, col, dx in tier_specs:
        xs_p = x + dx
        v_base = [summary.get(d, {}).get(base_k, {}).get(slice_key, {}).get("r_sys", np.nan) for d in ds5]
        v_up = [summary.get(d, {}).get(up_k, {}).get(slice_key, {}).get("r_sys", np.nan) for d in ds5]
        for xi, vb, vu in zip(xs_p, v_base, v_up):
            if np.isnan(vb) or np.isnan(vu):
                continue
            ax.plot([xi, xi], [vb, vu], color=col, lw=1.6, zorder=2)
        ax.scatter(xs_p, v_base, s=20, facecolors="white", edgecolors=col, linewidths=1.1, zorder=3)
        ax.scatter(xs_p, v_up, s=24, color=col, label=tlbl, zorder=4)
    ax.scatter([], [], s=18, facecolors="white", edgecolors=C_DARK, linewidths=1.0, label="Base+shift")
    ax.scatter([], [], s=20, color=C_DARK, label="+CKG+shift")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds5], rotation=26, ha="right", fontsize=6.4)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(0.0, 0.64)
    ax.set_title("b  PRESAGE GATPool (+shift)", loc="left", fontsize=7.6, pad=5)
    ax.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper right", columnspacing=0.5, handletextpad=0.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    ax = axes[2]
    ds4 = ["replogle_k562_essential", "replogle_rpe1_essential", "nadig_hepg2", "nadig_jurkat"]
    x4 = np.arange(len(ds4))
    pa_bars = [
        ("PertAdapt_Shuffled_CKG_selfDO", "Shuffled", C_LGRAY),
        ("PertAdapt_GO_untyped_selfDO", "GO+shift", C_PURPLE),
        ("PertAdapt_CKG", "CKG (no shift)", C_BLUE),
        ("PertAdapt_CKG_selfDO", "CKG+shift", C_TEAL),
    ]
    w4 = 0.20
    for idx, (mkey, mlbl, col) in enumerate(pa_bars):
        vals = [summary.get(d, {}).get(mkey, {}).get(slice_key, {}).get("r_sys", np.nan) for d in ds4]
        ax.bar(x4 + (idx - 1.5) * w4, vals, width=w4 * 0.92, color=col, label=mlbl, zorder=3)
    ax.axhline(0.0, color=C_DARK, lw=0.6, zorder=2)
    ax.set_xticks(x4)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds4], rotation=26, ha="right", fontsize=6.4)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(-0.07, 0.45)
    ax.set_title("c  PertAdapt (GB.Cell-3M)", loc="left", fontsize=7.6, pad=5)
    ax.legend(frameon=False, fontsize=5.1, ncol=2, loc="upper right", columnspacing=0.45, handletextpad=0.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    plt.tight_layout(w_pad=1.08)
    out = FIG_DIR / "fig4_plugin_sota.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    make_fig1_method()
    mp = CONF_DIR / "master_confirmatory_stats.json"
    if not mp.exists():
        print(f"Missing {mp}; generated Fig 1 only.")
        return
    master = json.loads(mp.read_text())
    make_fig2_sota(master)
    make_fig3_ablations_ood(master)
    make_fig4_plugin_sota(master)


if __name__ == "__main__":
    main()
