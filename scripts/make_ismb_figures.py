"""Generate publication-quality vector PDF figures for the ISMB/ECCB 2027 Bioinformatics
manuscript (paper/ckg/figures/fig1..fig4.pdf) directly from verified confirmatory JSONs.

Design principles (Robert Hoehndorf style guide):
  - Unified visual grammar: Okabe-Ito colorblind-safe palette, clean sans-serif typography,
    aligned multi-panel grids, zero chartjunk, zero overlapping labels, exact 95% CIs.
  - Every figure is sized for OUP Bioinformatics two-column (7.0 in) layout at 300 DPI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MAIN_DS = [
    ("replogle_k562_essential", "Replogle K562\n(essential)"),
    ("replogle_rpe1_essential", "Replogle RPE1\n(essential)"),
    ("nadig_hepg2", "Nadig HepG2\n(pre-2024 GO)"),
    ("nadig_jurkat", "Nadig Jurkat\n(pre-2024 GO)"),
    ("replogle_k562_gwps", "Replogle K562\n(GWPS)"),
]
DS_COMPACT = {
    "replogle_k562_essential": "K562 ess",
    "replogle_rpe1_essential": "RPE1 ess",
    "nadig_hepg2": "HepG2",
    "nadig_jurkat": "Jurkat",
    "replogle_k562_gwps": "K562 GWPS",
    "replogle_k562_gwps_cpx_ood": "GWPS OOD",
}


def make_fig1_method():
    """Figure 1: GO-Plus OWL logical-definition bridges & CKG-Pert architecture schematic
    (full-width 2-row layout sized cleanly in inches so zero text overflows or overlaps)."""
    fig = plt.figure(figsize=(7.1, 4.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.22)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    # Use inch-aligned coordinate space: width = 14.2 units (2 units per inch)
    for ax, ymax in ((axA, 3.6), (axB, 4.5)):
        ax.set_xlim(0, 14.2)
        ax.set_ylim(0, ymax)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#F5F7FA", ec=C_DARK, lw=0.9, fs=6.7, bold=False, tc=C_DARK, ha="center"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(p)
        tx = x + w / 2 if ha == "center" else x + 0.16
        ax.text(
            tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.22, zorder=3,
        )

    def arrow(ax, x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.05, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.5",
            color=color, linestyle=ls, linewidth=lw, zorder=4,
        )
        ax.add_patch(arr)

    # ===== PANEL A: Concrete verified GO-Plus bridge (BOP1 / NMD3 / LSG1 -> RPL5 / RPL11) =====
    axA.text(0.0, 3.48, "a   GO-Plus OWL logical definitions bridge assembly and export factors to constitutive subunits",
             fontsize=8.1, fontweight="bold", color=C_DARK, va="top")

    # Col 1: Perturbed genes (x=0.1..2.9)
    box(axA, 0.10, 2.25, 2.75, 0.78, "BOP1 (PeBoW assembly)\nNMD3, LSG1 (no complex)", fc="#FFF3E6", ec=C_ORANGE, bold=True, fs=6.1)
    box(axA, 0.10, 0.45, 2.75, 0.78, "RPL5, RPL11\n(60S structural subunits)", fc="#E6F2FA", ec=C_BLUE, bold=True, fs=6.2)

    # Col 2: Direct GO terms in go.obo (x=3.5..7.35)
    box(axA, 3.50, 2.25, 3.85, 0.78, "GO:0000027 (ribosomal LSU assembly)\nGO:0000055 / 0000054 (subunit export)", fc="#FFFFFF", ec=C_GRAY, fs=6.0)
    box(axA, 3.50, 0.45, 3.85, 0.78, "GO:0015934 (large ribosomal subunit)\nGO:0044391 (ribosomal subunit)", fc="#E6F2FA", ec=C_BLUE, lw=1.1, bold=True, fs=6.0)

    # Disconnect bar in go.obo
    axA.plot([3.60, 7.25], [1.73, 1.73], color=C_GRAY, ls=":", lw=0.9)
    axA.text(5.42, 1.82, "go.obo: BP and CC branches disconnected (no edge)", ha="center", va="bottom",
             fontsize=6.0, color=C_GRAY, style="italic")

    arrow(axA, 2.94, 2.64, 3.41, 2.64, color=C_ORANGE)
    arrow(axA, 2.94, 0.84, 3.41, 0.84, color=C_BLUE)

    # Col 3: GO-Plus OWL EquivalentClasses bridge (x=7.95..11.25)
    box(axA, 7.95, 1.05, 3.30, 1.98,
        "GO-Plus OWL EquivalentClasses\n(21,280 axioms; 2,325 BP↔CC↔MF)\n\nRO:0002588  results in assembly of\nRO:0004009  has primary input",
        fc="#E6F7F1", ec=C_TEAL, lw=1.1, fs=6.1)

    # Col 4: Resulting alignment (x=11.8..14.1)
    box(axA, 11.80, 0.45, 2.30, 2.58,
        "Constitutive\nCC Alignment\n\nBOP1, NMD3,\nLSG1, RPL5,\nRPL11 share\ntarget subunit\nfeature node",
        fc="#E6F2FA", ec=C_BLUE, lw=1.1, fs=6.2, bold=True)

    arrow(axA, 7.43, 2.64, 7.86, 2.35, color=C_TEAL, lw=1.2)
    arrow(axA, 7.86, 1.35, 7.43, 0.92, color=C_TEAL, lw=1.2)
    arrow(axA, 11.34, 2.04, 11.71, 2.04, color=C_BLUE, lw=1.2)
    axA.text(0.10, 0.05, "Verified in go-plus-2025-10-10-elk.json (also 9,818 external ChEBI/PR/CL definitions; 21,303 has_participant; 10,483 ChEBI roles).",
             fontsize=5.8, color=C_GRAY)

    # ===== PANEL B: CKG-Pert v1.0 Pipeline & Plug-in SOTA Adapter =====
    axB.text(0.0, 4.42, "b   CKG-Pert architecture: relation-typed kernels, empirical VI weighting, and neural plug-ins",
             fontsize=8.1, fontweight="bold", color=C_DARK, va="top")

    # Block 1: 7 Typed CKG blocks (x=0.10..3.45)
    box(axB, 0.10, 0.55, 3.35, 3.40,
        "7 Relation-Typed CKG Blocks\n"
        "1. Complex Portal subunits\n"
        "2. GO-Plus bridge-enriched GO\n"
        "3. Constitutive part_of / occurs_in\n"
        "4. Taxonomic GO is_a closure\n"
        "5. Sharp BP↔CC↔MF bridges\n"
        "6. 1-hop regulatory targets\n"
        "7. External ChEBI / PR / roles",
        fc="#F5F7FA", ec=C_BLUE, lw=1.0, fs=6.1, ha="left")

    # Block 2: Empirical VI (x=4.00..7.25, top)
    box(axB, 4.00, 2.25, 3.25, 1.70,
        "Empirical Residual-Agreement (VI)\n"
        "(fit strictly on inner training genes)\n"
        "Residual agreement $a_j$ per class $j$;\n"
        "weight $w_j = \\max(0, a_j)\\cdot\\mathrm{idf}_j^2$\n"
        "prunes noisy / mixed classes",
        fc="#E6F7F1", ec=C_TEAL, lw=1.0, fs=6.05)

    # Block 2b: Pruned on dev (x=4.00..7.25, bottom)
    box(axB, 4.00, 0.55, 3.25, 1.30,
        "Pruned on development splits\n"
        "Readout smoothing, steady-state\n"
        "$-1$ sign flip, cosine renorm., OmniPath",
        fc="#FAFAFA", ec=C_GRAY, lw=0.8, fs=5.9, tc=C_GRAY)

    # Block 3a: Standalone CKG-Pert (x=7.85..14.10, top)
    box(axB, 7.85, 2.45, 6.25, 1.50,
        "Standalone CKG-Pert (MKL-KRR + On-Target Correction)\n"
        "Scale-normalized MKL  $K_{\\mathrm{comb}} = (\\Sigma_b w_b K_b) / (\\Sigma_b w_b)$  (exact full-output MSE)\n"
        "Kernel Ridge Regression + on-target shift $\\mathrm{do}(g\\downarrow)$ on target gene",
        fc="#E6F2FA", ec=C_BLUE, lw=1.2, fs=6.15)

    # Block 3b: Plug-in SOTA adapter (x=7.85..14.10, bottom)
    box(axB, 7.85, 0.55, 6.25, 1.55,
        "Ontology Plug-in for Published Neural Architectures\n"
        "• TxPert (Exphormer-MG): inner-tr VI-CKG multi-graph replaces GO\n"
        "• PRESAGE (5-head GATPool & KRR): append VI-CKG to 8–40 sources\n"
        "• PertAdapt (GB.Cell-3M, loss_adapt): CKG graph + readout attn. mask",
        fc="#FFF3E6", ec=C_ORANGE, lw=1.05, fs=5.75, ha="left")

    arrow(axB, 3.54, 3.10, 3.91, 3.10, color=C_DARK, lw=1.15)
    arrow(axB, 7.34, 3.20, 7.76, 3.20, color=C_BLUE, lw=1.2)
    arrow(axB, 7.34, 2.55, 7.76, 1.55, color=C_ORANGE, lw=1.2)
    axB.text(0.10, 0.05, "Leak-free inner CV: VI weights, MKL weights, and KRR $\\alpha$ fit strictly inside training folds; Nadig GO features use pre-May-2024 GO-Plus and GAF.",
             fontsize=5.7, color=C_GRAY)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    out = FIG_DIR / "fig1_method.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_sota(master: dict, slice_key: str = "untouched"):
    """Figure 2: Master benchmark across all 5 datasets (r_sys on strictly untouched held-out splits)."""
    summary = master["summary"]
    fig, axes = plt.subplots(1, 5, figsize=(7.15, 3.55), sharey=True)

    # Order models cleanly from weak baselines up to CKG-Pert & plug-in SOTA (with matched +do on baselines)
    model_specs = [
        ("train_mean", "Train mean", C_LGRAY),
        ("shuffled_ckg", "Shuffled CKG", C_GRAY),
        ("scgpt", "scGPT (frozen)", "#999999"),
        ("gears", "GEARS (frozen)", "#888888"),
        ("lpm_selftrained_exact", "LPM (two-sided)", C_GOLD),
        ("complex_only_vi", "Complex-only + VI", "#6699CC"),
        ("untyped_go_krr_selfDO", "Untyped GO + do", C_SKY),
        ("random_7group_mkl_vi_selfDO", "Rand 7-grp MKL + do", "#AA9944"),
        ("TxPert_GO_untyped_selfDO", "TxPert (GO + do)", C_PURPLE),
        ("PertAdapt_GO_untyped_selfDO", "PertAdapt (GO + do)", "#882255"),
        ("NN_PRESAGE_Knowledge_35_selfDO", "PRESAGE GAT (K35+do)", C_ORANGE),
        ("NN_PRESAGE_Full_40_selfDO", "PRESAGE GAT (F40+do)", "#A63603"),
        ("ckg_pert", "CKG-Pert (standalone)", C_BLUE),
        ("NN_PRESAGE_Full_40_plus_CKG_selfDO", "PRESAGE GAT F40+CKG+do", C_TEAL),
        ("KRR_PRESAGE_Full_40_plus_CKG_selfDO", "PRESAGE KRR F40+CKG+do", "#006655"),
    ]
    y_pos = np.arange(len(model_specs))

    for ax, (ds, ds_lbl) in zip(axes, MAIN_DS):
        dmap = summary.get(ds, {})
        vals = []
        colors = []
        for mkey, _mlbl, col in model_specs:
            if mkey in dmap and dmap[mkey].get(slice_key):
                vals.append(dmap[mkey][slice_key]["r_sys"])
                colors.append(col)
            else:
                vals.append(np.nan)
                colors.append("#FFFFFF")

        valid_rounded = [round(v, 3) for v in vals if not np.isnan(v)]
        best_rounded = max(valid_rounded) if valid_rounded else np.nan

        for yi, (v, col, (mkey, _, _)) in enumerate(zip(vals, colors, model_specs)):
            if np.isnan(v):
                ax.text(0.02, yi, "n/a", va="center", ha="left", fontsize=5.6, color=C_GRAY, style="italic")
                continue
            is_best = round(v, 3) >= best_rounded - 1e-9
            ax.barh(yi, v, height=0.72, color=col, edgecolor=C_DARK if is_best else "none",
                    linewidth=0.75 if is_best else 0.0, zorder=3)
            ax.text(v + 0.012, yi, f"{v:.3f}", va="center", ha="left", fontsize=5.8,
                    fontweight="bold" if is_best else "normal",
                    color=C_DARK)

        # Reference vertical line at CKG-Pert
        if "ckg_pert" in dmap and dmap["ckg_pert"].get(slice_key):
            ax.axvline(dmap["ckg_pert"][slice_key]["r_sys"], color=C_BLUE, ls="--", lw=0.75, alpha=0.65, zorder=2)
        ax.set_title(ds_lbl, fontsize=7.4, pad=5)
        ax.set_xlabel("$r_{\\mathrm{sys}}$", fontsize=7.5)
        vmax = np.nanmax([v for v in vals if not np.isnan(v)]) if any(not np.isnan(v) for v in vals) else 0.6
        ax.set_xlim(0.0, max(vmax * 1.33, 0.40))
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([ml for _, ml, _ in model_specs], fontsize=6.4)
    axes[0].invert_yaxis()

    plt.tight_layout(w_pad=0.80)
    out = FIG_DIR / "fig2_sota_benchmark.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_ablations_ood(master: dict):
    """Figure 3: (a) Controlled surgical ablations Δr_sys with 95% CIs, (b) noCPX & Complex-Held-Out OOD,
    (c) Learned MKL block weights across benchmarks including component-grouped OOD."""
    summary = master["summary"]
    contrasts = master["contrasts"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.22, 1.12, 0.96]})

    # --- Panel A: Paired ablation contrasts with 95% gene-cluster bootstrap CIs ---
    ax = axes[0]
    abl_specs = [
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys", "MKL vs Flat concat", C_BLUE),
        ("S1a_CKGnoDO_vs_Rand7MKL_rsys", "Typed vs Rand 7-grp", C_PURPLE),
        ("H2a_GOPlus_vs_TrueGOobo_rsys", "GO+ vs true go.obo", C_TEAL),
        ("H2b_VI_vs_noVI_rsys", "VI vs IDF", C_ORANGE),
    ]
    ds_keys = [d for d, _ in MAIN_DS]
    x = np.arange(len(ds_keys))
    w = 0.19
    ymin_seen, ymax_seen = -0.008, 0.035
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
                ymin_seen = min(ymin_seen, r["ci_lo"] - 0.003)
                ymax_seen = max(ymax_seen, r["ci_hi"] + 0.008)
        offs = x + (idx - 1.5) * w
        ax.bar(offs, deltas, width=w * 0.92, color=col, label=clbl, zorder=3)
        ax.errorbar(offs, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=0.7, capsize=1.5, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys], rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Paired $\\Delta r_{\\mathrm{sys}}$ (95% CI)")
    ax.set_ylim(ymin_seen, ymax_seen)
    ax.set_title("a  Surgical ablations", loc="left", fontsize=7.9, pad=6)
    ax.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper left", columnspacing=0.45, handletextpad=0.3, handlelength=1.1)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel B: Non-complex strata (< 2 mates) + Complex-Held-Out OOD ---
    ax = axes[1]
    ood_ds = [
        ("replogle_k562_essential", "K562 ess", "no_cpx"),
        ("replogle_rpe1_essential", "RPE1 ess", "no_cpx"),
        ("nadig_hepg2", "HepG2", "no_cpx"),
        ("nadig_jurkat", "Jurkat", "no_cpx"),
        ("replogle_k562_gwps", "GWPS", "no_cpx"),
        ("replogle_k562_gwps_cpx_ood", "GWPS OOD", "all"),
    ]
    bars = [
        ("untyped_go_krr", "Untyped GO", C_LGRAY),
        ("random_7group_mkl_vi", "Rand 7-grp", C_SKY),
        ("mkl_go_obo_true_vi", "True go.obo", C_GOLD),
        ("ckg_pert_no_selfdo", "CKG (no do)", C_TEAL),
    ]
    x2 = np.arange(len(ood_ds))
    w2 = 0.20
    for idx, (mkey, mlbl, col) in enumerate(bars):
        vals = [summary.get(d, {}).get(mkey, {}).get(st, {}).get("r_sys", np.nan) for d, _, st in ood_ds]
        ax.bar(x2 + (idx - 1.5) * w2, vals, width=w2 * 0.92, color=col, label=mlbl, zorder=3)
    ax.axvline(4.5, ymin=0.0, ymax=0.78, color=C_GRAY, ls="--", lw=0.8, zorder=1)
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl, _ in ood_ds], rotation=28, ha="right", fontsize=6.4)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(0.0, 0.47)
    ax.set_title("b  <2-mate strata & OOD", loc="left", fontsize=7.9, pad=6)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper right", columnspacing=0.45, handletextpad=0.3, handlelength=1.1)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel C: Learned normalized MKL block weights across all 5 main datasets + component-grouped OOD ---
    ax = axes[2]
    ds_keys_w = ds_keys + ["replogle_k562_gwps_cpx_ood"]
    blocks = [
        ("complex", "Complex Portal", C_BLUE),
        ("goplus_enriched_dir", "GO-Plus dir.", C_TEAL),
        ("part_of", "part_of/occurs", C_SKY),
        ("tax_go", "Taxon. is_a", C_GOLD),
        ("goplus_sharp_bridge", "BP↔CC↔MF br.", C_ORANGE),
        ("reg1_goplus_unsigned", "1-hop reg.", C_PURPLE),
        ("goplus_ext", "Ext. ChEBI/PR", C_GRAY),
    ]
    mat = np.zeros((len(ds_keys_w), len(blocks)))
    for di, d in enumerate(ds_keys_w):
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
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys_w], rotation=28, ha="right", fontsize=6.3)
    ax.set_ylabel("MKL weight share")
    ax.set_ylim(0, 1.02)
    ax.set_title("c  MKL block weights", loc="left", fontsize=7.9, pad=6)
    ax.legend(frameon=False, fontsize=5.6, loc="center left", bbox_to_anchor=(1.01, 0.5), handletextpad=0.35)

    plt.tight_layout(w_pad=1.05)
    out = FIG_DIR / "fig3_ablations_ood.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig4_plugin_sota(master: dict, slice_key: str = "all"):
    """Figure 4: Factorial matched-do plug-in CKG upgrade across ALL THREE faithful neural architectures
    (TxPert Exphormer-MG, 5-head GATPool PRESAGE across all 3 tiers, loss_adapt PertAdapt GB.Cell-3M)."""
    summary = master["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.08, 1.15, 0.98]})

    # --- Panel A: TxPert Exphormer-MG (5 benchmarks, matched +do) ---
    ax = axes[0]
    ds5 = [d for d, _ in MAIN_DS]
    x = np.arange(len(ds5))
    tx_bars = [
        ("TxPert_Shuffled_CKG_selfDO", "Shuffled+do", C_LGRAY),
        ("TxPert_GO_untyped_selfDO", "GO+do", C_SKY),
        ("TxPert_CKG_only_selfDO", "CKG+do", C_BLUE),
        ("TxPert_MG_STRING_untypedGO_selfDO", "MG(STR+GO)+do", C_GOLD),
        ("TxPert_MG_STRING_CKG_selfDO", "MG(STR+CKG)+do", C_TEAL),
    ]
    w = 0.165
    for idx, (mkey, mlbl, col) in enumerate(tx_bars):
        vals = [summary.get(d, {}).get(mkey, {}).get(slice_key, {}).get("r_sys", np.nan) for d in ds5]
        ax.bar(x + (idx - 2.0) * w, vals, width=w * 0.92, color=col, label=mlbl, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds5], rotation=26, ha="right", fontsize=6.6)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(-0.01, 0.58)
    ax.set_title("a  TxPert (Exphormer-MG)", loc="left", fontsize=7.9, pad=6)
    ax.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper right", columnspacing=0.5, handletextpad=0.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel B: Faithful 5-head GATPool PRESAGE across all 3 tiers × 5 datasets (matched +do) ---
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
        ax.scatter(xs_p, v_base, s=22, facecolors="white", edgecolors=col, linewidths=1.1, zorder=3)
        ax.scatter(xs_p, v_up, s=26, color=col, label=tlbl, zorder=4)
    ax.scatter([], [], s=20, facecolors="white", edgecolors=C_DARK, linewidths=1.0, label="Base+do")
    ax.scatter([], [], s=22, color=C_DARK, label="+CKG+do")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds5], rotation=26, ha="right", fontsize=6.6)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(0.0, 0.68)
    ax.set_title("b  PRESAGE GATPool NN", loc="left", fontsize=7.9, pad=6)
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper right", columnspacing=0.55, handletextpad=0.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel C: Faithful PertAdapt (GB.Cell-3M, loss_adapt) across 4 benchmarks (matched +do) ---
    ax = axes[2]
    ds4 = ["replogle_k562_essential", "replogle_rpe1_essential", "nadig_hepg2", "nadig_jurkat"]
    x4 = np.arange(len(ds4))
    pa_bars = [
        ("PertAdapt_Shuffled_CKG_selfDO", "Shuffled+do", C_LGRAY),
        ("PertAdapt_GO_untyped_selfDO", "GO+do", C_PURPLE),
        ("PertAdapt_CKG", "CKG (no do)", C_BLUE),
        ("PertAdapt_CKG_selfDO", "CKG+do", C_TEAL),
    ]
    w4 = 0.20
    for idx, (mkey, mlbl, col) in enumerate(pa_bars):
        vals = [summary.get(d, {}).get(mkey, {}).get(slice_key, {}).get("r_sys", np.nan) for d in ds4]
        ax.bar(x4 + (idx - 1.5) * w4, vals, width=w4 * 0.92, color=col, label=mlbl, zorder=3)
    ax.axhline(0.0, color=C_DARK, lw=0.6, zorder=2)
    ax.set_xticks(x4)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds4], rotation=26, ha="right", fontsize=6.6)
    ax.set_ylabel("$r_{\\mathrm{sys}}$")
    ax.set_ylim(-0.06, 0.52)
    ax.set_title("c  PertAdapt (GB.Cell-3M)", loc="left", fontsize=7.9, pad=6)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper right", columnspacing=0.5, handletextpad=0.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    plt.tight_layout(w_pad=0.95)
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
