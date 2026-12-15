"""Generate publication-quality vector PDF figures for the ISMB/ECCB 2027 Bioinformatics
manuscript (paper-ismb2027/figures/fig1_method.pdf and fig2_ablations_ood.pdf) directly
from verified JSON outputs (v1.6.0).

Typography & sizing contract (R7.11):
  - Figures are authored at full OUP Bioinformatics two-column width (7.10 in) and included
    at width=\\textwidth (1.0x scale), with EVERY text element >= 6.5 pt at printed size
    (verified programmatically via pdftohtml -xml).
  - Duplicate bar chart of Table 1 (old Fig. 2) is removed so all three main tables sit at
    full template body size within 9 pages.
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
C_GRAY = "#555555"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ALL9_DS = [
    "replogle_k562_essential",
    "replogle_rpe1_essential",
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_gwps",
    "replogle_k562_gwps_cpx_ood",
    "orion_hek293t",
    "orion_hct116",
    "kolf21j_hipsc_strong",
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
    "kolf21j_hipsc_strong": "KOLF$^R$",
}


def make_fig1_method():
    """Figure 1: Two-panel methodological overview authored at 7.10 in with >=6.5 pt printed labels."""
    fig = plt.figure(figsize=(7.10, 3.55))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.08], hspace=0.18)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    for ax, ymax in ((axA, 3.90), (axB, 4.15)):
        ax.set_xlim(0, 14.2)
        ax.set_ylim(0, ymax)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#F5F7FA", ec=C_DARK, lw=0.9, ls="-", fs=6.6, bold=False, tc=C_DARK, ha="center"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2,
        )
        ax.add_patch(p)
        tx = x + w / 2 if ha == "center" else x + 0.14
        ax.text(
            tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.18, zorder=3,
        )

    def arrow(ax, x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.0,head_width=2.2",
            color=color, linestyle=ls, linewidth=lw, zorder=4,
        )
        ax.add_patch(arr)

    # Panel A: OWL-RO 5-block ontology kernel
    axA.text(
        0.0, 3.82,
        "a  OWL-RO five-block ontology kernel (pre-2022 Replogle; pre-2024 Nadig/Orion/KOLF)",
        fontsize=7.8, fontweight="bold", color=C_DARK, va="top",
    )

    box(
        axA, 0.06, 2.78, 3.35, 0.62,
        "EBI Complex Portal (9606)\n2,229 human assemblies",
        fc="#E6F2FA", ec=C_BLUE, lw=1.0, fs=6.6, ha="left",
    )
    box(
        axA, 0.06, 1.64, 3.35, 0.96,
        "GO-Plus OWL (ELK)\nGO:0032991 complex hierarchy\n+ heuristic EquivalentClasses",
        fc="#E6F7F1", ec=C_TEAL, lw=1.0, fs=6.55, ha="left",
    )
    box(
        axA, 0.06, 0.28, 3.35, 1.18,
        "Human GAF 2.2 RO Qualifiers\npart_of, involved_in, enables,\nacts_upstream_of*, located_in",
        fc="#FFF3E6", ec=C_ORANGE, lw=1.0, fs=6.55, ha="left",
    )

    box(
        axA, 3.82, 1.98, 3.35, 1.42,
        "Feature Projection (IDF)\nSubunits 1.0, CP-GO 0.9,\ndirect 0.7, bridges 0.6\n(BOP1/NMD3 -> GO:0015934)",
        fc="#E6F7F1", ec=C_TEAL, lw=1.0, fs=6.5, ha="left",
    )
    box(
        axA, 3.82, 0.28, 3.35, 1.44,
        "Matched Controls (Evaluated)\n• Flat union / Equal-weight\n• 20-seed Rand 5-blk\n• Asserted go-basic",
        fc="#FAFAFA", ec=C_GRAY, lw=0.85, ls="--", fs=6.5, ha="left",
    )

    blk_specs = [
        (2.88, "1. Complex Portal subunits", "#E6F2FA", C_BLUE, True),
        (2.23, "2. GO:0032991 + part_of + bridges", "#E6F7F1", C_TEAL, True),
        (1.58, "3. Biological process & upstream", "#FFF9E6", C_GOLD, False),
        (0.93, "4. Molecular function (enables)", "#F9EEF5", C_PURPLE, False),
        (0.28, "5. Spatial location (located_in)", "#F4F4F4", C_GRAY, False),
    ]
    for by, blbl, bfc, bec, bld in blk_specs:
        box(axA, 7.62, by, 6.50, 0.50, blbl, fc=bfc, ec=bec, lw=1.0 if bld else 0.8, fs=6.6, bold=bld, ha="left")

    # Inputs -> Feature Projection (IDF) -> 5 Disjoint Blocks
    arrow(axA, 3.47, 3.09, 3.76, 3.05, color=C_BLUE)
    arrow(axA, 3.47, 2.12, 3.76, 2.65, color=C_TEAL)
    arrow(axA, 3.47, 1.10, 3.76, 2.20, color=C_ORANGE)
    arrow(axA, 7.23, 3.12, 7.56, 3.13, color=C_BLUE)
    arrow(axA, 7.23, 2.75, 7.56, 2.48, color=C_TEAL)
    arrow(axA, 7.23, 2.45, 7.56, 1.83, color=C_GOLD)
    arrow(axA, 7.23, 2.25, 7.56, 1.18, color=C_PURPLE)
    arrow(axA, 7.23, 2.08, 7.56, 0.53, color=C_GRAY)
    # Dashed comparison arrow from Matched Controls -> 5-block partition
    arrow(axA, 5.50, 1.76, 5.50, 1.94, color=C_GRAY, ls="--", lw=0.85)

    # Panel B: Parallel-locked DM-OrthMKL
    axB.text(
        0.0, 4.18,
        "b  Parallel-locked DM-OrthMKL: preserving MSE-MKL mean-axis scale while tuning orthogonal direction",
        fontsize=7.8, fontweight="bold", color=C_DARK, va="top",
    )

    box(
        axB, 0.06, 2.08, 4.25, 1.56,
        "Mean-Axis Decomposition\n"
        "$y_i - \\mu_{\\mathrm{tr}} = \\bar{r}_i\\mathbf{1} + a_i\\hat{u} + y_i^{\\perp}$\n"
        "$r_{\\mathrm{sys}}^{\\perp}$: partial corr. removing $\\hat{u}$\n"
        "(0.000 null before +shift)",
        fc="#FFF3E6", ec=C_ORANGE, lw=1.0, fs=6.55, ha="left",
    )
    box(
        axB, 0.06, 0.28, 4.25, 1.50,
        "IDF Block Kernels $K_b$\n"
        "• Standalone: 5 OWL-RO blocks\n"
        "• Multi-source: 6 PRESAGE tiers\n"
        "  + Complex Portal + GO complex",
        fc="#E6F2FA", ec=C_BLUE, lw=1.0, fs=6.55, ha="left",
    )

    box(
        axB, 4.78, 2.28, 4.45, 1.36,
        "1. Locked MSE Parallel Path\n"
        "Fit independent MSE-MKL $\\hat{Y}_{\\mathrm{MSE}}$\n"
        "Lock $\\hat{Y}_{\\mathrm{DM}}^{\\parallel} \\equiv \\hat{Y}_{\\mathrm{MSE}}^{\\parallel}$ ($<10^{-12}$)",
        fc="#F5F7FA", ec=C_DARK, lw=1.0, fs=6.55, ha="left",
    )
    box(
        axB, 4.78, 0.28, 4.45, 1.72,
        "2. Orthogonal Direction Path\n"
        "$z_i(p) = y_i^{\\perp}/(\\|y_i^{\\perp}\\|_2 + \\tau_0)^p - \\bar{z}$\n"
        "Inner-CV $r_{\\mathrm{sys}}^{\\perp}$ selects $(\\gamma^{\\perp}, \\alpha^{\\perp}, p)$\n"
        "(tested vs untempered $p{=}0$ MKL)",
        fc="#E6F7F1", ec=C_TEAL, lw=1.1, fs=6.5, ha="left",
    )

    box(
        axB, 9.70, 0.28, 4.42, 3.36,
        "Reconstruction (Pre-Shift)\n\n"
        "$\\hat{Y}_{\\mathrm{DM}} = \\hat{Y}_{\\mathrm{MSE}}^{\\parallel} + \\beta_0 P_{\\perp}(\\hat{D}_{\\mathrm{te}})$\n"
        "+ median on-target shift\n\n"
        "• Parallel lock $<10^{-12}$ pre-shift\n"
        "• Zero orth. output if $K_{\\mathrm{te,tr}}^{\\perp}=0$\n"
        "• $r_{\\mathrm{sys}}^{\\perp}$ gains in Tier-MKL only;\n"
        "  MSE safer standalone & on MSE/retr",
        fc="#E6F2FA", ec=C_BLUE, lw=1.1, fs=6.55, ha="left",
    )

    arrow(axB, 4.38, 2.86, 4.71, 2.86, color=C_DARK)
    arrow(axB, 4.38, 1.03, 4.71, 1.12, color=C_TEAL)
    arrow(axB, 4.38, 2.38, 4.71, 1.55, color=C_ORANGE)
    arrow(axB, 9.30, 2.95, 9.63, 2.60, color=C_DARK)
    arrow(axB, 9.30, 1.15, 9.63, 1.45, color=C_TEAL)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.985, bottom=0.015)
    out = FIG_DIR / "fig1_method.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_ablations_biology(master: dict):
    """Figure 2: Three-panel exploratory ablations, HCT116 membership split, and per-complex
    recovery authored at 7.10 in with EVERY label >= 6.5 pt at printed size."""
    contrasts_unt = master["contrasts_untouched"]
    contrasts_all = master["contrasts"]
    ea = master.get("endpoint_audit", {})
    ds_keys = [d for d in ALL9_DS if d in master["summary"]]

    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.75), gridspec_kw={"width_ratios": [1.32, 0.92, 1.24]})

    # Panel A: Exploratory ablations across 8 screens (OOD uses full 5-fold CV)
    ax = axes[0]
    abl_specs = [
        ("O_OWL5MSE_vs_Rand5MSE", "OWL-RO vs Rand 5-blk", C_SKY),
        ("O_OWLOrth_vs_OWL5MSE", "OWL-Orth vs OWL-RO", C_BLUE),
        ("O_TierMKL_OWLOrth_vs_TierMKL", "Tier+Cpx2-Orth vs Tier", C_TEAL),
        ("O_TierMKL_OWLOrth_vs_STRv12KRR", "Tier+Cpx2-Orth vs STRING", C_ORANGE),
    ]
    x = np.arange(len(ds_keys))
    w = 0.19
    ymin_s, ymax_s = -0.012, 0.058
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
                ymax_s = max(ymax_s, r["ci_hi"] + 0.022)
        offs = x + (idx - 1.5) * w
        ax.bar(offs, deltas, width=w * 0.90, color=col, label=clbl, zorder=3)
        ax.errorbar(offs, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.0, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_COMPACT[d] for d in ds_keys], rotation=35, ha="right", fontsize=6.6)
    ax.set_ylabel("Paired $\\Delta r_{\\mathrm{sys}}^{\\perp}$ (95% CI)", fontsize=7.0)
    ax.set_ylim(ymin_s, ymax_s)
    ax.set_title("a  Ablations & KOLF$^R$ holdout", loc="left", fontsize=7.6, pad=4)
    ax.legend(frameon=False, fontsize=6.5, ncol=1, loc="upper right", handletextpad=0.3, handlelength=0.9, borderpad=0.1, labelspacing=0.18)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Panel B: HCT116 Complex Portal membership split
    ax = axes[1]
    hct_aud = ea.get("hct116_registered_audit", {})
    hct_items = [
        ("H1", "primary"),
        ("H2", "primary"),
        ("H4", "primary"),
        ("H5", "primary"),
        ("H7", "primary"),
        ("S2", "secondary"),
        ("S5", "secondary"),
    ]
    xb = np.arange(len(hct_items))
    wb = 0.35
    in_d, in_lo, in_hi = [], [], []
    out_d, out_lo, out_hi = [], [], []
    for cid, fam in hct_items:
        rd = hct_aud.get(fam, {}).get(cid, {})
        ri = rd.get("in_cp_r_sys_orth", {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        ro = rd.get("out_cp_r_sys_orth", {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        in_d.append(ri["delta"]); in_lo.append(max(0.0, ri["delta"] - ri["ci_lo"])); in_hi.append(max(0.0, ri["ci_hi"] - ri["delta"]))
        out_d.append(ro["delta"]); out_lo.append(max(0.0, ro["delta"] - ro["ci_lo"])); out_hi.append(max(0.0, ro["ci_hi"] - ro["delta"]))
    ax.bar(xb - wb / 2, in_d, width=wb * 0.90, color=C_BLUE, label="In CP (1,409)", zorder=3)
    ax.errorbar(xb - wb / 2, in_d, yerr=[in_lo, in_hi], fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.0, zorder=4)
    ax.bar(xb + wb / 2, out_d, width=wb * 0.90, color=C_ORANGE, label="Outside (7,578)", zorder=3)
    ax.errorbar(xb + wb / 2, out_d, yerr=[out_lo, out_hi], fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.0, zorder=4)
    ax.axhline(0.0, color=C_DARK, lw=0.75)
    ax.set_xticks(xb)
    ax.set_xticklabels([cid for cid, _ in hct_items], rotation=35, ha="right", fontsize=6.6)
    ax.set_ylabel("HCT116 $\\Delta r_{\\mathrm{sys}}^{\\perp}$", fontsize=7.0)
    ax.set_ylim(-0.010, 0.041)
    ax.set_title("b  HCT116 split", loc="left", fontsize=7.6, pad=4)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", handletextpad=0.3, handlelength=0.9, borderpad=0.1, labelspacing=0.18)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Panel C: Per-complex biological recovery on HCT116 (compact 9-bar highlight for >=6.5 pt labels)
    ax = axes[2]
    pc = ea.get("per_complex", {}).get("orion_hct116", {})
    short_names = {
        "CPX:CPX-846": "INO80 (5)",
        "CPX:CPX-974": "SRCAP (5)",
        "CPX:CPX-915": "TFIID (5)",
        "CPX:CPX-900": "SAGA (9)",
        "CPX:CPX-26393": "Integrator (5)",
        "CPX:CPX-5226": "39S mito. (38)",
        "CPX:CPX-26450": "B-act-II (8)",
        "CPX:CPX-6129": "TIM23 (7)",
        "CPX:CPX-6123": "Cpx IV (7)",
    }
    rec_by_id = {
        r["complex_id"]: r
        for r in (pc.get("top20_by_tierCpxIDF_orth", []) + pc.get("bottom5_by_tierCpxIDF_orth", []))
    }
    plot_ids = [
        "CPX:CPX-846", "CPX:CPX-974", "CPX:CPX-915", "CPX:CPX-900",
        "CPX:CPX-26393", "CPX:CPX-5226", "CPX:CPX-26450",
        "CPX:CPX-6129", "CPX:CPX-6123",
    ]
    cpx_labels, cpx_deltas, cpx_cols, cpx_notes = [], [], [], []
    for cid in plot_ids:
        r = rec_by_id.get(cid)
        if not r:
            continue
        d = r["delta_tierCpxIDF_vs_tier_orth"]
        cpx_labels.append(short_names[cid])
        cpx_deltas.append(d)
        cpx_cols.append(C_TEAL if d >= 0 else C_ORANGE)
        cpx_notes.append(f"{d:+.2f}")
    yc = np.arange(len(cpx_labels))
    ax.barh(yc, cpx_deltas, height=0.66, color=cpx_cols, zorder=3)
    ax.axvline(0.0, color=C_DARK, lw=0.75)
    if pc:
        med = pc.get("median_delta_tierCpxIDF_orth", 0.0)
        ax.axvline(med, color=C_BLUE, ls="--", lw=0.8, zorder=2)
        ax.text(med + 0.012, len(cpx_labels) - 0.55, f"med +{med:.2f}", fontsize=6.5, color=C_BLUE, va="bottom", ha="left")
    for yi, (d, note) in enumerate(zip(cpx_deltas, cpx_notes)):
        if d >= 0:
            ax.text(d + 0.010, yi, note, va="center", ha="left", fontsize=6.5, color=C_DARK)
        else:
            ax.text(d - 0.010, yi, note, va="center", ha="right", fontsize=6.5, color=C_ORANGE)
    ax.set_yticks(yc)
    ax.set_yticklabels(cpx_labels, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(-0.14, 0.36)
    ax.set_xlabel("Complex $\\Delta r_{\\mathrm{sys}}^{\\perp}$", fontsize=7.0)
    n_imp = pc.get("n_improved_tierCpxIDF_vs_tier_orth", 0)
    n_tot = pc.get("n_complexes", 0)
    ax.set_title(f"c  HCT116 ({n_imp}/{n_tot})", loc="left", fontsize=7.6, pad=4)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    plt.tight_layout(w_pad=0.55)
    out = FIG_DIR / "fig2_ablations_ood.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    make_fig1_method()
    mp = CONF_DIR / "master_confirmatory_stats.json"
    if not mp.exists():
        print(f"Missing {mp}; generated Fig 1 only.")
        return
    master = json.loads(mp.read_text())
    make_fig2_ablations_biology(master)


if __name__ == "__main__":
    main()
