"""Generate publication-quality vector PDF figures for the ISMB/ECCB 2027 Bioinformatics
manuscript (paper-ismb2027/figures/fig1..fig3.pdf) directly from verified JSON outputs (v1.4.0).

Design principles:
  - Unified visual grammar: Okabe-Ito colorblind-safe palette, clean sans-serif typography,
    aligned multi-panel grids, zero chartjunk, zero overlapping labels, exact asymmetric
    full-graph Complex Portal component-cluster 95% CIs.
  - Every figure is sized for OUP Bioinformatics two-column (7.1-7.25 in) layout at 300 DPI.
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
    "axes.titlesize": 7.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 5.8,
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
ALL8_DS = [
    "replogle_k562_essential",
    "replogle_rpe1_essential",
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_gwps",
    "replogle_k562_gwps_cpx_ood",
    "orion_hek293t",
    "orion_hct116",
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
    """Figure 1: Two-panel methodological overview of OWL-RO 5-block ontology decomposition
    and zero-shrinkage-inflation DM-OrthMKL + multi-source Tier-MKL integration."""
    fig = plt.figure(figsize=(7.20, 3.45))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.15], hspace=0.22)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    for ax, ymax in ((axA, 3.85), (axB, 4.15)):
        ax.set_xlim(0, 14.4)
        ax.set_ylim(0, ymax)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#F5F7FA", ec=C_DARK, lw=0.9, ls="-", fs=5.8, bold=False, tc=C_DARK, ha="center"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.07,rounding_size=0.13",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2,
        )
        ax.add_patch(p)
        tx = x + w / 2 if ha == "center" else x + 0.14
        ax.text(
            tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.18, zorder=3,
        )

    def arrow(ax, x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.0, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.2,head_width=2.3",
            color=color, linestyle=ls, linewidth=lw, zorder=4,
        )
        ax.add_patch(arr)

    # Panel A: OWL-RO 5-block decomposition (strictly non-crossing 3-column flow)
    axA.text(
        0.0, 3.78,
        "a   OWL-RO 5-block ontology kernel: ELK-entailed GO:0032991 complex hierarchy + GAF 2.2 RO qualifiers",
        fontsize=7.3, fontweight="bold", color=C_DARK, va="top",
    )

    # Left column: 3 curated sources aligned vertically with their target blocks
    box(
        axA, 0.08, 2.74, 3.15, 0.62,
        "EBI Complex Portal (9606)\n2,229 stoichiometric complexes",
        fc="#E6F2FA", ec=C_BLUE, lw=1.05, fs=5.45, ha="left",
    )
    box(
        axA, 0.08, 1.66, 3.15, 0.94,
        "ELK-Classified GO-Plus OWL\n"
        "GO:0032991 complex hierarchy\n"
        "(2,129 subclasses + 178 part_of;\n"
        "4,593 pre-2024 human genes)",
        fc="#E6F7F1", ec=C_TEAL, lw=1.05, fs=5.35, ha="left",
    )
    box(
        axA, 0.08, 0.34, 3.15, 1.18,
        "Human GAF 2.2 RO Qualifiers\n"
        "• part_of (9,927 sharp assertions)\n"
        "• involved_in / acts_upstream_of*\n"
        "• enables / contributes_to\n"
        "• located_in / is_active_in (120,387)",
        fc="#FFF3E6", ec=C_ORANGE, lw=1.0, fs=5.3, ha="left",
    )

    # Middle column: semantic operations (aligned with no crossing!)
    box(
        axA, 3.72, 2.74, 3.25, 0.62,
        "Direct Stoichiometric Mapping\n+ Complex-Level GO Annotations",
        fc="#F5F9FD", ec=C_BLUE, lw=0.9, fs=5.35, ha="left",
    )
    box(
        axA, 3.72, 1.56, 3.25, 1.04,
        "Complex-Targeted GO-Plus Bridges\n"
        "RO:0002588 / 2590 / 2592 / 4009\n"
        "BOP1, NMD3, LSG1 -> GO:0015934\n"
        "(large ribosomal subunit)",
        fc="#E6F7F1", ec=C_TEAL, lw=1.0, fs=5.3, ha="left",
    )
    box(
        axA, 3.72, 0.34, 3.25, 1.08,
        "RO-Qualifier Partition (IDF)\n"
        "Isolates noisy spatial annotations;\n"
        "matched against Flat OWL-RO union\n"
        "(exact same features, 1 flat block)",
        fc="#FAFAFA", ec=C_GRAY, lw=0.85, ls="--", fs=5.25, ha="left", tc=C_DARK,
    )

    # Right column: 5 semantic blocks
    blk_specs = [
        (2.82, "1. Complex Portal subunits (stoichiometric assemblies)", "#E6F2FA", C_BLUE, True),
        (2.20, "2. OWL GO:0032991 + GAF part_of + complex bridges", "#E6F7F1", C_TEAL, True),
        (1.58, "3. GAF involved_in (BP) + acts_upstream_of* (upstream)", "#FFF9E6", C_GOLD, False),
        (0.96, "4. GAF enables / contributes_to (MF)", "#F9EEF5", C_PURPLE, False),
        (0.34, "5. GAF located_in / is_active_in (isolated spatial noise)", "#F4F4F4", C_GRAY, False),
    ]
    for by, blbl, bfc, bec, bld in blk_specs:
        box(axA, 7.45, by, 6.85, 0.48, blbl, fc=bfc, ec=bec, lw=1.05 if bld else 0.8, fs=5.5, bold=bld, ha="left")

    # Clean strictly non-crossing left->middle->right arrows
    arrow(axA, 3.31, 3.05, 3.64, 3.05, color=C_BLUE)
    arrow(axA, 3.31, 2.13, 3.64, 2.13, color=C_TEAL)
    arrow(axA, 3.31, 1.38, 3.64, 1.72, color=C_TEAL, lw=0.9)
    arrow(axA, 3.31, 0.88, 3.64, 0.88, color=C_ORANGE)
    arrow(axA, 7.05, 3.05, 7.37, 3.06, color=C_BLUE, lw=1.15)
    arrow(axA, 7.05, 2.86, 7.37, 2.52, color=C_BLUE, lw=0.85)
    arrow(axA, 7.05, 2.15, 7.37, 2.40, color=C_TEAL, lw=1.15)
    arrow(axA, 7.05, 1.18, 7.37, 1.80, color=C_GOLD, lw=0.95)
    arrow(axA, 7.05, 0.90, 7.37, 1.20, color=C_PURPLE, lw=0.95)
    arrow(axA, 7.05, 0.62, 7.37, 0.58, color=C_GRAY, lw=0.95)

    # Panel B: DM-OrthMKL & Zero-Shrinkage-Inflation Guarantee
    axB.text(
        0.0, 4.08,
        "b   Zero-shrinkage-inflation DM-OrthMKL: separating target-specific orthogonal direction from mean-axis scale",
        fontsize=7.3, fontweight="bold", color=C_DARK, va="top",
    )

    box(
        axB, 0.08, 2.02, 4.10, 1.56,
        "Orthogonal Residual Decomposition\n"
        "$y_i - \\mu_{\\mathrm{tr}} = \\bar{r}_i\\mathbf{1} + \\alpha_i \\hat{u} + y_i^{\\perp}$\n"
        "• Standard $r_{\\mathrm{sys}}$ rewards shrinkage along $-\\mu_{\\mathrm{tr}}$\n"
        "  (No-change $p=0$ scores 0.024\u20130.177)\n"
        "• $r_{\\mathrm{sys}}^{\\perp}$ projects out $\\hat{u} = \\mu_{\\mathrm{tr}}/\\|\\mu_{\\mathrm{tr}}\\|_2$ (exact 0 null)",
        fc="#FFF3E6", ec=C_ORANGE, lw=1.05, fs=5.35, ha="left",
    )
    box(
        axB, 0.08, 0.42, 4.10, 1.28,
        "IDF Cosine Block Kernels $K_b$\n"
        "• Standalone: 5 OWL-RO blocks\n"
        "• Multi-source: 6 PRESAGE F40 tiers +\n"
        "  Complex Portal + OWL-complex block\n"
        "(all filters & weights fit inside train folds)",
        fc="#E6F2FA", ec=C_BLUE, lw=1.0, fs=5.35, ha="left",
    )

    box(
        axB, 4.75, 2.25, 4.45, 1.33,
        "1. Locked MSE Parallel Path\n"
        "Fit exact inner-CV MSE MKL $\\hat{Y}_{\\mathrm{MSE}}$\n"
        "Lock $\\hat{Y}_{\\mathrm{DM}}^{\\parallel} \\equiv \\hat{Y}_{\\mathrm{MSE}}^{\\parallel}$\n"
        "$\\Rightarrow$ Zero shrinkage inflation along $-\\mu_{\\mathrm{tr}}$",
        fc="#F5F7FA", ec=C_DARK, lw=1.0, fs=5.35, ha="left",
    )
    box(
        axB, 4.75, 0.42, 4.45, 1.54,
        "2. Power-Tempered Orthogonal Direction Path\n"
        "$Z_i = y_i^{\\perp} / (\\|y_i^{\\perp}\\|_2 + \\tau_0)^p - \\bar{Z}$, $p \\in [0, 1]$\n"
        "Select $(\\gamma^{\\perp}, \\alpha^{\\perp}, p)$ via closed-form inner-CV\n"
        "maximizing $r_{\\mathrm{sys}}^{\\perp}$ (Cholesky cached); fit 1-param\n"
        "zero-intercept L2 scale $\\beta_0 \\geq 0$ on OOF $P_{\\perp}(\\hat{D})$",
        fc="#E6F7F1", ec=C_TEAL, lw=1.15, fs=5.3, ha="left",
    )

    box(
        axB, 9.75, 0.42, 4.55, 3.16,
        "Reconstruction & Guarantees\n\n"
        "$\\hat{Y}_{\\mathrm{DM}} = \\hat{Y}_{\\mathrm{MSE}}^{\\parallel} + \\beta_0 P_{\\perp}(\\hat{D}_{\\mathrm{te}})$\n"
        "+ training-median on-target shift\n\n"
        "• Exact 0 orthogonal signal for\n"
        "  unannotated targets ($K_{\\mathrm{te,tr}}=0$)\n"
        "• Preserves MSE calibration & boosts\n"
        "  retrieval across 5/5 active screens\n"
        "• SNR boundary: MSE wins when\n"
        "  inner-CV $r_{\\mathrm{sys}}^{\\perp} \\leq 0.05$ (HEK/HCT)",
        fc="#E6F2FA", ec=C_BLUE, lw=1.2, fs=5.4, ha="left",
    )

    arrow(axB, 4.26, 2.85, 4.66, 2.85, color=C_DARK, lw=1.05)
    arrow(axB, 4.26, 1.06, 4.66, 1.15, color=C_TEAL, lw=1.15)
    arrow(axB, 4.26, 2.35, 4.66, 1.50, color=C_ORANGE, lw=0.95)
    arrow(axB, 9.28, 2.85, 9.66, 2.55, color=C_DARK, lw=1.05)
    arrow(axB, 9.28, 1.18, 9.66, 1.45, color=C_TEAL, lw=1.15)
    axB.text(
        0.08, 0.04,
        "Nadig and X-Atlas/Orion (HEK293T, HCT116) use pre-2024 GO-Plus (2023-11-15) and GAF ($\\leq$2023-12-31); OWL-RO and DM-OrthMKL were prototyped only on active development folds.",
        fontsize=5.2, color=C_GRAY,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    out = FIG_DIR / "fig1_method.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_sota(master: dict, slice_key: str = "untouched"):
    """Figure 2: 7-screen benchmark comparing mean-orthogonalized r_sys_orth (solid bars,
    zero-null primary endpoint) layered against standard r_sys (light ghost bars + diamond)
    so the No-change shrinkage artifact and OWL-RO / DM-OrthMKL gains are visible at a glance."""
    summary = master["summary"]
    present = [(ds, lbl) for ds, lbl in MAIN_DS if ds in summary]
    fig, axes = plt.subplots(1, len(present), figsize=(7.25, 2.95), sharey=True)

    model_specs = [
        ("no_change", "No-change (p = 0)", C_GRAY),
        ("lpm_selftrained_exact", "LPM two-sided (no shift)", C_GOLD),
        ("go_lsa_svd_krr_selfDO", "GO-Plus SVD-128", "#88BBDD"),
        ("genepert_ridge_selfDO", "GenePert ridge", "#CC8800"),
        ("untyped_go_krr_selfDO", "Untyped GO KRR", C_SKY),
        ("flat_concat_idf_selfDO", "Flat concat IDF", "#7799AA"),
        ("cpx_vs_rest_2block_idf_selfDO", "Complex | GO 2-blk IDF", "#3388CC"),
        ("flat_owl_ro_concat_dmorth_selfDO", "Flat OWL-RO (DM)", "#9988AA"),
        ("owl_ro_5blk_mse_selfDO", "OWL-RO 5-blk (MSE)", "#005599"),
        ("owl_ro_5blk_dmorth_selfDO", "OWL-Orth (OWL-RO+DM)", C_BLUE),
        ("KRR_PRESAGE_Knowledge_35_selfDO", "PRESAGE KRR K35", "#CC5500"),
        ("KRR_PRESAGE_Full_40_selfDO", "PRESAGE KRR F40", "#8C2D04"),
        ("KRR_PRESAGE_F40_TierMKL_selfDO", "PRESAGE F40 Tier-MKL", "#779955"),
        ("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "Tier-MKL + CpxIDF", "#44AA77"),
        ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "Tier-MKL + OWL-RO (MSE)", "#118866"),
        ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "Tier-MKL + OWL-Orth", C_TEAL),
        ("KRR_PRESAGE_Full_40_plus_CKG_selfDO", "PRESAGE F40 + 7-blk", C_PURPLE),
    ]
    y_pos = np.arange(len(model_specs))

    for ax_i, (ax, (ds, ds_lbl)) in enumerate(zip(axes, present)):
        dmap = summary.get(ds, {})
        orth_vals, sys_vals, colors = [], [], []
        for mkey, _mlbl, col in model_specs:
            md = dmap.get(mkey, {}).get(slice_key, {})
            if "r_sys_orth" in md:
                orth_vals.append(md["r_sys_orth"])
                sys_vals.append(md.get("r_sys", np.nan))
                colors.append(col)
            else:
                orth_vals.append(np.nan)
                sys_vals.append(np.nan)
                colors.append("#FFFFFF")

        valid_o = [round(v, 3) for v in orth_vals if not np.isnan(v)]
        best_o = max(valid_o) if valid_o else np.nan
        all_finite = [v for v in (orth_vals + sys_vals) if not np.isnan(v)]
        vmax = max(all_finite) if all_finite else 0.5
        xlim_hi = max(vmax * 1.62, 0.075 if ds == "orion_hek293t" else 0.115)

        for yi, (vo, vs, col) in enumerate(zip(orth_vals, sys_vals, colors)):
            if np.isnan(vo):
                ax.text(0.03 * xlim_hi, yi, "n/a", va="center", ha="left", fontsize=4.6, color=C_GRAY, style="italic")
                continue
            is_best = round(vo, 3) >= best_o - 1e-9
            # Faint ghost bar for standard r_sys showing shrinkage inflation gap
            if not np.isnan(vs) and vs > vo + 0.001:
                ax.barh(yi, vs, height=0.72, color=col, alpha=0.22, edgecolor=col, linewidth=0.4, linestyle=":", zorder=2)
                ax.scatter([vs], [yi], s=7, marker="D", facecolors="white", edgecolors=C_DARK, linewidths=0.45, zorder=4)
            # Solid foreground bar for target-specific r_sys_orth
            ax.barh(
                yi, vo, height=0.72, color=col,
                edgecolor=C_DARK if is_best else "none",
                linewidth=0.75 if is_best else 0.0, zorder=3,
            )
            tx = max(vo, vs if not np.isnan(vs) else 0.0, 0.0) + 0.055 * xlim_hi
            ax.text(
                tx, yi, f"{vo:.3f}", va="center", ha="left", fontsize=4.65,
                fontweight="bold" if is_best else "normal", color=C_DARK,
            )

        # Reference vertical line at 2-block IDF r_sys_orth
        ref_md = dmap.get("cpx_vs_rest_2block_idf_selfDO", {}).get(slice_key, {})
        if "r_sys_orth" in ref_md:
            ax.axvline(ref_md["r_sys_orth"], color=C_BLUE, ls="--", lw=0.65, alpha=0.6, zorder=1)

        ax.set_title(ds_lbl, fontsize=6.4, pad=3.5)
        ax.set_xlabel("$r_{\\mathrm{sys}}^{\\perp}$ (solid) / $r_{\\mathrm{sys}}$ ($\\diamond$)", fontsize=5.3)
        ax.set_xlim(min(0.0, min(all_finite) - 0.002) if all_finite else 0.0, xlim_hi)
        ax.tick_params(axis="x", labelsize=5.4)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([ml for _, ml, _ in model_specs], fontsize=5.7)
    axes[0].invert_yaxis()

    plt.tight_layout(w_pad=0.30)
    out = FIG_DIR / "fig2_sota_benchmark.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_ablations_biology(master: dict):
    """Figure 3: Three-panel mechanistic & biological validation:
    (a) Controlled 2x2 factorial ablations (Delta r_sys_orth with exact asymmetric 95% CIs across all 8 screens),
    (b) Prospective HCT116 Complex Portal membership split (in_cp vs out_cp under r_sys_orth),
    (c) Per-complex biological consequences on named HCT116 macromolecular assemblies (77/104 improved + worst 2)."""
    contrasts_unt = master["contrasts_untouched"]
    contrasts_all = master["contrasts"]
    ea = master.get("endpoint_audit", {})
    ds_keys = [d for d in ALL8_DS if d in master["summary"]]

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.55), gridspec_kw={"width_ratios": [1.30, 0.96, 1.18]})

    # Panel A: Controlled 2x2 factorial ablations across all 8 screens (OOD uses full 5-fold CV)
    ax = axes[0]
    abl_specs = [
        ("O_OWL5MSE_vs_FlatOWLMSE", "OWL-RO vs Flat (MSE)", C_SKY),
        ("O_OWLOrth_vs_2blkIDF", "OWL-Orth vs 2-blk IDF", C_BLUE),
        ("O_TierMKL_OWLOrth_vs_TierMKL", "Tier+OWL-Orth vs Tier", C_TEAL),
        ("O_TierMKL_OWLOrth_vs_TierMKLCpxIDF", "Tier+OWL-Orth vs +CpxIDF", C_ORANGE),
    ]
    x = np.arange(len(ds_keys))
    w = 0.19
    ymin_s, ymax_s = -0.010, 0.048
    for idx, (ckey, clbl, col) in enumerate(abl_specs):
        info_u = contrasts_unt.get(ckey, {}).get("per_dataset", {})
        info_a = contrasts_all.get(ckey, {}).get("per_dataset", {})
        deltas, lo_err, hi_err = [], [], []
        for d in ds_keys:
            r = info_a.get(d) if d == "replogle_k562_gwps_cpx_ood" else info_u.get(d)
            if r is None:
                deltas.append(0.0); lo_err.append(0.0); hi_err.append(0.0)
            else:
                deltas.append(r["delta"])
                lo_err.append(max(0.0, r["delta"] - r["ci_lo"]))
                hi_err.append(max(0.0, r["ci_hi"] - r["delta"]))
                ymin_s = min(ymin_s, r["ci_lo"] - 0.004)
                ymax_s = max(ymax_s, r["ci_hi"] + 0.019)
        offs = x + (idx - 1.5) * w
        ax.bar(offs, deltas, width=w * 0.92, color=col, label=clbl, zorder=3)
        ax.errorbar(offs, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=0.58, capsize=1.1, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys], rotation=32, ha="right", fontsize=5.8)
    ax.set_ylabel("Paired $\\Delta r_{\\mathrm{sys}}^{\\perp}$ (95% CI)")
    ax.set_ylim(ymin_s, ymax_s)
    ax.set_title("a  Factorial ablations (all 8 screens)", loc="left", fontsize=7.0, pad=4)
    ax.legend(frameon=False, fontsize=4.35, ncol=2, loc="upper right", bbox_to_anchor=(1.01, 1.01), columnspacing=0.35, handletextpad=0.25, handlelength=0.85)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Panel B: HCT116 Complex Portal membership split (in_cp n=1,409 vs out_cp n=7,578) under r_sys_orth
    ax = axes[1]
    hct_aud = ea.get("hct116_registered_audit", {})
    hct_items = [
        ("H1", "primary", "H1: 2-blk vs GO"),
        ("H2", "primary", "H2: 2-blk vs Flat"),
        ("H4", "primary", "H4: Tier+Cpx"),
        ("H5", "primary", "H5: Tier+2blk"),
        ("H7", "primary", "H7: 7-blk vs 2-blk"),
        ("S2", "secondary", "S2: MSigDB rew."),
        ("S5", "secondary", "S5: Tier+CpxIDF"),
    ]
    xb = np.arange(len(hct_items))
    wb = 0.34
    in_d, in_lo, in_hi = [], [], []
    out_d, out_lo, out_hi = [], [], []
    for cid, fam, _lbl in hct_items:
        rd = hct_aud.get(fam, {}).get(cid, {})
        ri = rd.get("in_cp_r_sys_orth", {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        ro = rd.get("out_cp_r_sys_orth", {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        in_d.append(ri["delta"]); in_lo.append(max(0.0, ri["delta"] - ri["ci_lo"])); in_hi.append(max(0.0, ri["ci_hi"] - ri["delta"]))
        out_d.append(ro["delta"]); out_lo.append(max(0.0, ro["delta"] - ro["ci_lo"])); out_hi.append(max(0.0, ro["ci_hi"] - ro["delta"]))
    ax.bar(xb - wb / 2, in_d, width=wb * 0.92, color=C_BLUE, label="In Complex Portal (1,409)", zorder=3)
    ax.errorbar(xb - wb / 2, in_d, yerr=[in_lo, in_hi], fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.1, zorder=4)
    ax.bar(xb + wb / 2, out_d, width=wb * 0.92, color=C_ORANGE, label="Outside CP (7,578)", zorder=3)
    ax.errorbar(xb + wb / 2, out_d, yerr=[out_lo, out_hi], fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.1, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([cid for cid, _, _ in hct_items], rotation=0, fontsize=5.8)
    ax.set_ylabel("HCT116 $\\Delta r_{\\mathrm{sys}}^{\\perp}$ (95% CI)")
    ax.set_ylim(-0.010, 0.041)
    ax.set_title("b  HCT116 membership split", loc="left", fontsize=7.0, pad=4)
    ax.legend(frameon=False, fontsize=4.75, loc="upper right", handletextpad=0.3, handlelength=0.95)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Panel C: Per-complex biological recovery on HCT116 (deduplicated top assemblies + worst 2)
    ax = axes[2]
    pc = ea.get("per_complex", {}).get("orion_hct116", {})
    # Short readable biological labels keyed by verified Complex Portal IDs
    short_names = {
        "CPX:CPX-846": "INO80 (n=5)",
        "CPX:CPX-974": "SRCAP (n=5)",
        "CPX:CPX-915": "TFIID (n=5)",
        "CPX:CPX-6802": "SAGA-KAT2B (n=8)",
        "CPX:CPX-900": "SAGA-KAT2A (n=9)",
        "CPX:CPX-26393": "Integrator (n=5)",
        "CPX:CPX-978": "NuA4 HAT (n=7)",
        "CPX:CPX-5226": "39S mitorib. (n=38)",
        "CPX:CPX-26450": "Splice. B-act (n=8)",
        "CPX:CPX-5225": "28S mitorib. (n=21)",
        "CPX:CPX-6129": "TIM23 (n=7)",
        "CPX:CPX-6123": "Resp. Cpx IV (n=7)",
    }
    rec_by_id = {
        r["complex_id"]: r
        for r in (pc.get("top20_by_tierCpxIDF_orth", []) + pc.get("bottom5_by_tierCpxIDF_orth", []))
    }
    plot_ids = [
        "CPX:CPX-846", "CPX:CPX-974", "CPX:CPX-915", "CPX:CPX-900",
        "CPX:CPX-26393", "CPX:CPX-978", "CPX:CPX-5226", "CPX:CPX-26450",
        "CPX:CPX-5225", "CPX:CPX-6129", "CPX:CPX-6123",
    ]
    cpx_labels, cpx_deltas, cpx_cols, cpx_notes = [], [], [], []
    for cid in plot_ids:
        r = rec_by_id.get(cid)
        if not r:
            continue
        d = r["delta_tierCpxIDF_vs_tier_orth"]
        mt = r["models"].get("KRR_PRESAGE_F40_TierMKL_selfDO", {})
        mc = r["models"].get("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", {})
        cpx_labels.append(short_names[cid])
        cpx_deltas.append(d)
        cpx_cols.append(C_TEAL if d >= 0 else C_ORANGE)
        if mt and mc and d > 0:
            dsgn = (mc["top20_sign_acc"] - mt["top20_sign_acc"]) * 100.0
            cpx_notes.append(f"+{d:.2f} (+{dsgn:.0f}% sgn)")
        else:
            cpx_notes.append(f"{d:+.2f}")
    yc = np.arange(len(cpx_labels))
    ax.barh(yc, cpx_deltas, height=0.68, color=cpx_cols, zorder=3)
    ax.axvline(0.0, color=C_DARK, lw=0.7)
    if pc:
        med = pc.get("median_delta_tierCpxIDF_orth", 0.0)
        ax.axvline(med, color=C_BLUE, ls="--", lw=0.75, zorder=2)
        ax.text(med + 0.008, len(cpx_labels) - 0.55, f"med +{med:.3f}", fontsize=4.4, color=C_BLUE, va="bottom", ha="left")
    for yi, (d, note) in enumerate(zip(cpx_deltas, cpx_notes)):
        if d >= 0:
            ax.text(d + 0.007, yi, note, va="center", ha="left", fontsize=4.45, color=C_DARK)
        else:
            ax.text(d - 0.007, yi, note, va="center", ha="right", fontsize=4.45, color=C_ORANGE)
    ax.set_yticks(yc)
    ax.set_yticklabels(cpx_labels, fontsize=5.25)
    ax.invert_yaxis()
    ax.set_xlim(-0.145, 0.445)
    ax.set_xlabel("Complex $\\Delta r_{\\mathrm{sys}}^{\\perp}$ (Tier+CpxIDF $-$ Tier)")
    n_imp = pc.get("n_improved_tierCpxIDF_vs_tier_orth", 0)
    n_tot = pc.get("n_complexes", 0)
    ax.set_title(f"c  HCT116 complexes ({n_imp}/{n_tot} improved)", loc="left", fontsize=7.0, pad=4)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    plt.tight_layout(w_pad=0.65)
    out = FIG_DIR / "fig3_ablations_ood.pdf"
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
    make_fig3_ablations_biology(master)


if __name__ == "__main__":
    main()
