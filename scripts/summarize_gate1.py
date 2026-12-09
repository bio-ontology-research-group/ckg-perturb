"""Compile all Gate 1 dev/training-only results directly from saved JSON/CSV artifacts
with zero hand-copied numbers, into results/gate1_tables.md.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))
from ckg_perturb.config import get_paths

RES = get_paths().results_dir
ORIX = RES / "orix"
DATASETS = ["K562_ess_trCV", "RPE1_ess_trCV", "HepG2_valF1", "Jurkat_valF1", "K562_gwps_valF1"]


def main():
    r1 = json.loads((RES / "gate1_results.json").read_text())
    r2 = json.loads((RES / "gate1_round2_results.json").read_text())
    r3 = json.loads((RES / "gate1_round3_results.json").read_text())
    lo = json.loads((RES / "gate1_lpm_and_ood.json").read_text())

    idx_r1 = {(x["dataset"], x["variant"]): x for x in r1}
    idx_r2 = {(x["dataset"], x["variant"]): x for x in r2}
    idx_r3 = {(x["dataset"], x["variant"]): x for x in r3}
    idx_lpm = {x["dataset"]: x for x in lo["lpm_selftrained"]}

    idx_pkrr = {}
    idx_pnn = {}
    idx_txp = {}
    for ds in DATASETS:
        p1 = ORIX / f"presage_krr_{ds}.json"
        if p1.exists():
            for x in json.loads(p1.read_text()):
                idx_pkrr[(ds, x["variant"])] = x
        p2 = ORIX / f"presage_nn_{ds}.json"
        if p2.exists():
            for x in json.loads(p2.read_text()):
                idx_pnn[(ds, x["variant"])] = x
        p3 = ORIX / f"txpert_{ds}.json"
        if p3.exists():
            for x in json.loads(p3.read_text()):
                idx_txp[(ds, x["variant"])] = x

    lines = ["# Programmatically Compiled Gate 1 Summary Tables (Zero Test Splits Touched)\n"]

    # Table 1: Master SOTA comparison across all 5 dev benchmarks (r_sys / r_delta / L2)
    lines.append("## Table 1: Master Comparison Across All 5 Dev Benchmarks (`r_sys` | `r_delta` | `L2`)\n")
    lines.append("| Method / Source Tier | K562 ess (trCV) | RPE1 ess (trCV) | HepG2 (valF1, pre-2024) | Jurkat (valF1, pre-2024) | K562 gwps (valF1) |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    def fmt_cell(d):
        if d is None:
            return "—"
        return f"**{d['r_sys']:.4f}** / {d['r_delta']:.4f} / {d['l2']:.3f}"

    rows_t1 = [
        ("`train_mean`", lambda ds: idx_r1[(ds, "00_train_mean")]["all"]),
        ("`lpm_selftrained` (Ahlmann-Eltze 2025)", lambda ds: idx_lpm[ds]["lpm_selftrained"]),
        ("`Untyped GO KRR` (GEARS-style)", lambda ds: idx_r1[(ds, "01_B1_untyped_go_krr")]["all"]),
        ("`STRINGdb v11.5 + untyped GO KRR`", lambda ds: idx_r1[(ds, "13b_STRINGdb_plus_untypedGO")]["all"]),
        ("`PRESAGE_NN MSigDB_GO` (8 pathway sources)", lambda ds: idx_pnn[(ds, "PRESAGE_MSigDB_GO")]["mean_all"]),
        ("`PRESAGE_NN Knowledge_35` (GenePT+BioGPT+ESM2+STRING+MSigDB)", lambda ds: idx_pnn[(ds, "PRESAGE_Knowledge_35")]["mean_all"]),
        ("`PRESAGE_KRR Knowledge_35` (same 35 sources)", lambda ds: idx_pkrr[(ds, "PRESAGE_Knowledge_35")]["mean_all"]),
        ("`PRESAGE_NN Full_40` (+DepMap+FunkOPS+Periscope)", lambda ds: idx_pnn[(ds, "PRESAGE_Full_40")]["mean_all"]),
        ("`PRESAGE_KRR Full_40` (same 40 sources)", lambda ds: idx_pkrr[(ds, "PRESAGE_Full_40")]["mean_all"]),
        ("**`CKG-Pert` (Pure GO-Plus + Complex Portal, R1 `10_C2a`, NO STRING/LLMs/screens)**", lambda ds: idx_r1[(ds, "10_C2a_MKL_CKG_VI_selfDO")]["all"]),
        ("**`CKG-Pert + STRINGdb` (`13c`)**", lambda ds: idx_r1[(ds, "13c_STRINGdb_plus_CKG_MKL_VI")]["all"]),
        ("**`PRESAGE_NN Full_40 + CKG-Pert + selfDO` (Plug-in!)**", lambda ds: idx_pnn[(ds, "PRESAGE_Full_40_plus_CKG_selfDO")]["mean_all"]),
        ("**`PRESAGE_KRR Full_40 + CKG-Pert + selfDO` (Plug-in!)**", lambda ds: idx_pkrr[(ds, "PRESAGE_Full_40_plus_CKG_selfDO")]["mean_all"]),
        ("`Track B: Other cell line only` (`14a`)", lambda ds: idx_r1[(ds, "14a_TrackB_other_screen_only")]["all"]),
        ("**`Track B: Other cell line + CKG-Pert` (`14b`)**", lambda ds: idx_r1[(ds, "14b_TrackB_other_plus_CKG_MKL")]["all"]),
        ("`Curveball-shuffled CKG control` (`12_CTRL`)", lambda ds: idx_r1[(ds, "12_CTRL_shuffled_CKG_VI")]["all"]),
    ]
    for label, fn in rows_t1:
        cells = [fmt_cell(fn(ds)) for ds in DATASETS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    # Table 2: Clean Round 3 Component Ablation (Semantic typing, GO-Plus, Prop 1 VI)
    lines.append("\n## Table 2: Round 3 Clean Ablation (`-MSE` MKL, `r_sys` / `noCPX r_sys` / `L2`)\n")
    lines.append("| Variant | K562 ess | RPE1 ess | HepG2 (pre-2024) | Jurkat (pre-2024) | K562 gwps |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for vname, label in [
        ("R3_01_flat_goplus_VI_MSE", "Flat union (identical GO-Plus facts + VI)"),
        ("R3_02_MKL_obo_noCosNorm", "Relation-Typed MKL (`go.obo` + Complex Portal + VI, NO GO-Plus)"),
        ("R3_04_MKL_GP_noCosNorm", "**Relation-Typed MKL (+ GO-Plus logical definitions + VI)**"),
        ("R3_05_MKL_GP_CosNorm_VI", "GO-Plus MKL + VI (CosNorm)"),
        ("R3_06_MKL_GP_CosNorm_noVI", "GO-Plus MKL, **NO VI** (IDF only, CosNorm)"),
    ]:
        cells = []
        for ds in DATASETS:
            x = idx_r3[(ds, vname)]
            cells.append(f"**{x['all']['r_sys']:.4f}** / {x['no_cpx']['r_sys']:.4f} / {x['all']['l2']:.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    # Table 3: Complex-Held-Out OOD split on K562_gwps (0 complex overlap!)
    lines.append("\n## Table 3: `K562_gwps` Complex-Held-Out OOD Split (`leaked_mates = 0`, n_va=546, 206 in unseen complexes)\n")
    lines.append("| Variant | `r_delta` | `r_sys` | `r_sys20` | `L2` | `heldoutCPX r_sys` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for x in lo["gwps_complex_heldout_ood"]:
        a = x["all"]; h = x["heldout_cpx"]
        lines.append(f"| `{x['variant']}` | {a['r_delta']:.4f} | **{a['r_sys']:.4f}** | {a['r_sys20']:.4f} | {a['l2']:.3f} | **{h['r_sys']:.4f}** |")

    # Table 4: Plug-in CKG upgrade on PRESAGE_NN across ALL 5 datasets x ALL 3 tiers (delta r_sys)
    lines.append("\n## Table 4: Plug-in CKG Upgrade on `PRESAGE_NN` (`r_sys`: Base → `+CKG` → `+CKG+selfDO`)\n")
    lines.append("| Tier | K562 ess | RPE1 ess | HepG2 | Jurkat | K562 gwps |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for base, ckg_v, do_v in [
        ("PRESAGE_MSigDB_GO", "PRESAGE_MSigDB_GO_plus_CKG", None),
        ("PRESAGE_Knowledge_35", "PRESAGE_Knowledge_35_plus_CKG", "PRESAGE_Knowledge_35_plus_CKG_selfDO"),
        ("PRESAGE_Full_40", "PRESAGE_Full_40_plus_CKG", "PRESAGE_Full_40_plus_CKG_selfDO"),
    ]:
        cells = []
        for ds in DATASETS:
            b = idx_pnn[(ds, base)]["mean_all"]["r_sys"]
            c = idx_pnn[(ds, ckg_v)]["mean_all"]["r_sys"]
            if do_v:
                d_v = idx_pnn[(ds, do_v)]["mean_all"]["r_sys"]
                cells.append(f"{b:.4f} → **{c:.4f}** → **{d_v:.4f}** (`+{d_v-b:.4f}`)")
            else:
                cells.append(f"{b:.4f} → **{c:.4f}** (`+{c-b:.4f}`)")
        lines.append(f"| `{base}` | " + " | ".join(cells) + " |")

    # Table 5: Plug-in CKG upgrade on unmodified TxPert (Exphormer-MG)
    lines.append("\n## Table 5: Plug-in CKG Upgrade on Unmodified `TxPert` (`Exphormer-MG`, 3 seeds)\n")
    lines.append("| Dataset | Variant | `r_delta` | `r_sys` (mean ± std) | `ens r_sys` | `r_sys20` | `L2` | `noCPX r_sys` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for ds in DATASETS:
        for v in ["TxPert_GO_untyped", "TxPert_CKG_only", "TxPert_CKG_only_selfDO", "TxPert_Shuffled_CKG", "TxPert_STRING_only", "TxPert_MG_STRING_untypedGO", "TxPert_MG_STRING_CKG", "TxPert_MG_STRING_CKG_selfDO"]:
            if (ds, v) in idx_txp:
                x = idx_txp[(ds, v)]
                a = x["mean_all"]; s = x["std_all"]
                lines.append(
                    f"| `{ds}` | `{v}` | {a['r_delta']:.4f} | {a['r_sys']:.4f} ± {s['r_sys']:.4f} | "
                    f"**{x['ens_all']['r_sys']:.4f}** | {a['r_sys20']:.4f} | {a['l2']:.3f} | {x['mean_no_cpx']['r_sys']:.4f} |"
                )

    # Table 6: Orix GPU utilization audit
    lines.append("\n## Table 6: Orix GPU Utilization Audit (`nvidia-smi -l 10`)\n")
    lines.append("| Log File | Samples | Mean Util | Active Mean Util | Max Util |")
    lines.append("|---|---:|---:|---:|---:|")
    for p in sorted(ORIX.glob("*_gpu.csv")):
        vals = []
        with open(p) as fh:
            r = csv.reader(fh)
            next(r, None)
            for row in r:
                if len(row) >= 2:
                    try: vals.append(int(row[1].replace("%", "").strip()))
                    except: pass
        if vals:
            act = [v for v in vals if v > 0]
            lines.append(f"| `{p.name}` | {len(vals)} | {sum(vals)/len(vals):.1f}% | {sum(act)/max(len(act),1):.1f}% | {max(vals)}% |")

    out_path = RES / "gate1_tables.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
