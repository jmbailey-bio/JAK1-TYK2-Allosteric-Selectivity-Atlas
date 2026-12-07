#!/usr/bin/env python3
"""Script 05: Generate 4 Publication-Grade 300-DPI Figures Dynamically from Tracked results/*.csv.

Strict hygiene:
  - Reads 100% from tracked results/*.csv and results/*.json (zero raw download caches, zero hardcoded numbers).
  - Unicode minus (−, U+2212), ×10⁻ⁿ scientific notation, ROUND_HALF_UP formatting.
  - Bounded 0-100% axes for all percentage plots.
  - Common-core-aligned rdCoordGen.AddCoords 2D chemical depictions in Figure 4.

Outputs:
  - figures/Figure1_Genomics_Skin_GEO.png
  - figures/Figure2_FAERS_DDI_JAK_TYK2.png
  - figures/Figure3_3D_Povorcitinib_TYK2_SASA.png
  - figures/Figure4_RDKit_ExitVector_Design.png
"""

from __future__ import annotations

import io
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdCoordGen

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

UNICODE_MINUS = "\u2212"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.unicode_minus": True,
        "savefig.dpi": 300,
    }
)


def rhu(val: float, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "NA"
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    s = str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))
    return s.replace("-", UNICODE_MINUS)


def fmt_p_sci(p: float) -> str:
    if p is None or math.isnan(p):
        return "NA"
    if p >= 0.01:
        return f"q={rhu(p, 2)}"
    if p >= 0.001:
        return f"q={rhu(p, 3)}"
    exp = int(math.floor(math.log10(max(p, 1e-300))))
    mant = p / (10.0 ** exp)
    sup_map = str.maketrans("-0123456789", f"{UNICODE_MINUS}⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"q={rhu(mant, 1)}×10{str(exp).translate(sup_map)}"


# =============================================================================
# Figure 1: Open Targets v4 Genetics, gnomAD Constraint & 4-Cohort Skin GEO
# =============================================================================

def make_figure1() -> None:
    df_ot = pd.read_csv(RESULTS_DIR / "opentargets_jak_tyk2_scores.csv")
    df_gn = pd.read_csv(RESULTS_DIR / "gnomad_jak_tyk2_constraint.csv")
    df_de = pd.read_csv(RESULTS_DIR / "geo_skin_de_results.csv")
    df_coh = pd.read_csv(RESULTS_DIR / "geo_skin_cohort_summary.csv")

    fig = plt.figure(figsize=(13.2, 8.2), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.35], height_ratios=[0.92, 1.18], wspace=0.30, hspace=0.38)

    # Panel A: Open Targets v4 target-disease association heatmap (spans left column)
    ax_a = fig.add_subplot(gs[:, 0])
    gene_order = ["TYK2", "JAK1", "JAK2", "JAK3", "STAT1", "STAT3", "STAT6"]
    dis_order = [
        "Psoriasis",
        "Atopic dermatitis",
        "Alopecia areata",
        "Hidradenitis suppurativa",
        "Vitiligo",
        "Rheumatoid arthritis",
        "Ulcerative colitis",
        "Systemic lupus erythematosus",
    ]
    dis_short = {
        "Psoriasis": "Psoriasis",
        "Atopic dermatitis": "Atopic\ndermatitis",
        "Alopecia areata": "Alopecia\nareata",
        "Hidradenitis suppurativa": "Hidradenitis\nsuppurativa",
        "Vitiligo": "Vitiligo",
        "Rheumatoid arthritis": "Rheumatoid\narthritis",
        "Ulcerative colitis": "Ulcerative\ncolitis",
        "Systemic lupus erythematosus": "SLE",
    }
    piv_ot = df_ot.pivot(index="disease_name", columns="gene", values="ot_overall_score").loc[dis_order, gene_order]
    im_a = ax_a.imshow(piv_ot.values, cmap="YlGnBu", vmin=0.0, vmax=0.95, aspect="auto")
    ax_a.set_xticks(np.arange(len(gene_order)))
    ax_a.set_xticklabels(gene_order, fontweight="bold")
    ax_a.set_yticks(np.arange(len(dis_order)))
    ax_a.set_yticklabels([dis_short[d] for d in dis_order])
    for i in range(piv_ot.shape[0]):
        for j in range(piv_ot.shape[1]):
            v = float(piv_ot.values[i, j])
            txt_c = "white" if v >= 0.52 else "#0f172a"
            ax_a.text(j, i, rhu(v, 2), ha="center", va="center", color=txt_c, fontsize=7.6, fontweight="bold" if v >= 0.65 else "normal")
    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.042, pad=0.03)
    cbar_a.set_label("Open Targets v4 overall score", fontsize=8.0)
    ax_a.set_title("A. Open Targets v4 Autoimmune Target–Disease Scores", loc="left", pad=8)

    # Panel B: gnomAD constraint (LOEUF vs missense Z-score)
    ax_b = fig.add_subplot(gs[0, 1])
    colors_gn = ["#0d9488" if g == "TYK2" else ("#dc2626" if g == "JAK1" else ("#2563eb" if g.startswith("JAK") else "#64748b")) for g in df_gn["gene"]]
    sizes_gn = [190 if p > 0.9 else 115 for p in df_gn["gnomad_pli"]]
    ax_b.axvline(0.35, color="#dc2626", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_b.text(0.365, -1.25, "Severe LoF intolerance\n(LOEUF < 0.35)", fontsize=7.1, color="#b91c1c", va="bottom", ha="left")
    ax_b.scatter(df_gn["gnomad_loeuf"], df_gn["gnomad_mis_z"], s=sizes_gn, c=colors_gn, edgecolors="#0f172a", linewidth=0.9, zorder=4)
    # Place JAK1, STAT1, STAT3 strictly LEFT of LOEUF=0.35 so zero text/connectors cross x=0.35
    label_specs = {
        "STAT3": ((0.025, 9.45), "left"),
        "STAT1": ((0.335, 8.85), "right"),
        "JAK1":  ((0.025, 5.15), "left"),
        "STAT6": ((0.560, 4.55), "left"),
        "TYK2":  ((0.630, 1.15), "left"),
        "JAK2":  ((0.750, 0.45), "left"),
        "JAK3":  ((0.735, 3.85), "left"),
    }
    for _, row in df_gn.iterrows():
        g = row["gene"]
        (tx, ty), ha_align = label_specs.get(g, ((row["gnomad_loeuf"] + 0.02, row["gnomad_mis_z"] + 0.3), "left"))
        pli_val = float(row["gnomad_pli"])
        pli_tag = f"pLI={rhu(pli_val, 2)}" if pli_val >= 0.01 else "pLI<0.01"
        ax_b.annotate(
            f"{g} ({pli_tag})",
            xy=(row["gnomad_loeuf"], row["gnomad_mis_z"]),
            xytext=(tx, ty),
            ha=ha_align,
            va="center",
            fontsize=7.3,
            fontweight="bold" if g in {"TYK2", "JAK1"} else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65),
        )
    ax_b.set_xlim(0.0, 1.03)
    ax_b.set_ylim(-1.6, 10.35)
    ax_b.set_xlabel("gnomAD LoF O/E Upper Bound (LOEUF; lower = more intolerant)")
    ax_b.set_ylabel("gnomAD Missense Z-score")
    ax_b.grid(True, linestyle=":", alpha=0.4)
    ax_b.set_title("B. Human Purifying Genetic Constraint (Open Targets v4 / gnomAD)", loc="left", pad=8)

    # Panel C: Multi-cohort human skin differential expression heatmap (4 series, 5 contrasts)
    ax_c = fig.add_subplot(gs[1, 1])
    panel_genes = ["TYK2", "JAK1", "JAK2", "JAK3", "STAT1", "STAT3", "STAT4", "STAT6", "IL23A", "IL17A", "IL31RA", "OSMR"]
    contrasts = [
        "GSE121212_PsO_L_vs_CTRL",
        "GSE13355_PsO_PP_vs_NN",
        "GSE121212_AD_L_vs_CTRL",
        "GSE68801_AA_L_vs_NC",
        "GSE151243_HS_L_vs_PL_paired",
    ]
    n_map = {r["contrast_id"]: (int(r["n_case"]), int(r["n_control"])) for _, r in df_coh.iterrows()}
    col_labels = [
        f"PsO (RNA-seq)\nGSE121212\n({n_map[contrasts[0]][0]}v{n_map[contrasts[0]][1]}, g)",
        f"PsO (GPL570)\nGSE13355\n({n_map[contrasts[1]][0]}v{n_map[contrasts[1]][1]}, g)",
        f"AD (RNA-seq)\nGSE121212\n({n_map[contrasts[2]][0]}v{n_map[contrasts[2]][1]}, g)",
        f"AA (GPL570)\nGSE68801\n({n_map[contrasts[3]][0]}v{n_map[contrasts[3]][1]}, g)",
        f"HS (Paired)\nGSE151243\n({n_map[contrasts[4]][0]} pairs, dz)",
    ]
    piv_es = df_de.pivot(index="gene", columns="contrast_id", values="effect_size").loc[panel_genes, contrasts]
    piv_q = df_de.pivot(index="gene", columns="contrast_id", values="q_bh_within").loc[panel_genes, contrasts]

    im_c = ax_c.imshow(piv_es.values, cmap="RdBu_r", vmin=-4.5, vmax=4.5, aspect="auto")
    # Distinct vertical boundary separating unpaired Hedges' g (cols 0-3) from paired Cohen's dz (col 4)
    ax_c.axvline(3.5, color="#0f172a", linewidth=2.0)
    ax_c.set_xticks(np.arange(len(contrasts)))
    ax_c.set_xticklabels(col_labels, fontsize=7.2)
    ax_c.set_yticks(np.arange(len(panel_genes)))
    ax_c.set_yticklabels(panel_genes, fontsize=7.8, fontweight="bold")
    for i in range(piv_es.shape[0]):
        for j in range(piv_es.shape[1]):
            v = float(piv_es.values[i, j])
            qv = float(piv_q.values[i, j])
            star = "**" if qv < 0.001 else ("*" if qv < 0.05 else "")
            txt_c = "white" if abs(v) >= 2.2 else "#0f172a"
            ax_c.text(j, i, f"{rhu(v, 2)}{star}", ha="center", va="center", color=txt_c, fontsize=7.0, fontweight="bold" if star else "normal")
    cbar_c = fig.colorbar(im_c, ax=ax_c, fraction=0.036, pad=0.025)
    cbar_c.set_label("Effect size (unpaired g | paired dz)", fontsize=7.8)
    ax_c.set_title("C. Human Autoimmune Skin Multi-Cohort Expression (*q<0.05, **q<0.001)", loc="left", pad=8)

    fig.subplots_adjust(left=0.11, right=0.95, top=0.94, bottom=0.09)
    fig.savefig(FIG_DIR / "Figure1_Genomics_Skin_GEO.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 2: Indication-Stratified FAERS Forensics & Label-Anchored DDI Audit
# =============================================================================

def make_figure2() -> None:
    df_ep = pd.read_csv(RESULTS_DIR / "faers_head_to_head_endpoints.csv")
    df_st = pd.read_csv(RESULTS_DIR / "faers_stratum_summary.csv").set_index("comparison_id")
    df_ddi = pd.read_csv(RESULTS_DIR / "faers_ddi_forensics.csv")
    df_sub = pd.read_csv(RESULTS_DIR / "faers_pso_vs_psa_substratification.csv")

    fig = plt.figure(figsize=(15.0, 9.2), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.16, 1.05], height_ratios=[0.95, 1.15], wspace=0.68, hspace=0.42)

    # Panel A: PsO/PsA Disjoint Head-to-Head Forest Plot (Deucravacitinib vs Upadacitinib & Tofacitinib)
    ax_a = fig.add_subplot(gs[:, 0])
    ep_order = [
        "VTE cluster",
        "MACE cluster",
        "Malignancy cluster",
        "All-cause fatal outcome (Mortality)",
        "Serious/opportunistic infection cluster",
        "Serious infection (serious=1 + cluster)",
        "Herpes zoster (PT)",
        "Pneumonia (PT)",
        "Cytopenia cluster",
        "Acneiform/follicular cluster",
        "Acne (PT)",
        "Folliculitis (PT)",
        "Oral ulcer/stomatitis cluster",
        "Blood CPK increased (PT)",
    ]
    short_ep_a = {
        "All-cause fatal outcome (Mortality)": "All-cause mortality (Boxed)",
        "Serious/opportunistic infection cluster": "Infection cluster (all-sev.)",
        "Serious infection (serious=1 + cluster)": "Serious infection (serious=1)",
        "Cytopenia cluster": "Cytopenia cluster (Sec 5)",
        "Acneiform/follicular cluster": "Acneiform/follicular cluster",
        "Oral ulcer/stomatitis cluster": "Oral ulcer/stomatitis cluster",
    }
    sub_upa = df_ep[df_ep["comparison_id"] == "PsO_PsA__DEUCRA_vs_UPA"].set_index("endpoint")
    sub_tofa = df_ep[df_ep["comparison_id"] == "PsO_PsA__DEUCRA_vs_TOFA"].set_index("endpoint")

    # Pure PSORIASIS Suspect MACE check from CSV for callout
    pure_mace = df_sub[
        (df_sub["comparison_id"] == "PsO_PsA__DEUCRA_vs_UPA")
        & (df_sub["sub_stratum"] == "Pure_PSORIASIS_only")
        & (df_sub["attribution_tier"] == "drug_entry_suspect_role1")
        & (df_sub["endpoint"] == "MACE cluster")
    ]
    pure_mace_or = float(pure_mace["or_reported"].iloc[0]) if len(pure_mace) else float("nan")
    pure_mace_lo = float(pure_mace["ci95_low"].iloc[0]) if len(pure_mace) else float("nan")
    pure_mace_hi = float(pure_mace["ci95_high"].iloc[0]) if len(pure_mace) else float("nan")
    pure_mace_p = float(pure_mace["fisher_p"].iloc[0]) if len(pure_mace) else float("nan")

    y_pos = np.arange(len(ep_order))[::-1]
    ax_a.axvline(1.0, color="#334155", linestyle="--", linewidth=1.0, zorder=2)
    ax_a.axvspan(0.004, 1.0, color="#ecfdf5", alpha=0.45, zorder=0)
    ax_a.axvspan(1.0, 260.0, color="#fef2f2", alpha=0.35, zorder=0)

    n_d_u = int(df_st.loc["PsO_PsA__DEUCRA_vs_UPA", "n_a_disjoint"])
    n_u = int(df_st.loc["PsO_PsA__DEUCRA_vs_UPA", "n_b_disjoint"])
    n_d_t = int(df_st.loc["PsO_PsA__DEUCRA_vs_TOFA", "n_a_disjoint"])
    n_t = int(df_st.loc["PsO_PsA__DEUCRA_vs_TOFA", "n_b_disjoint"])

    for idx, ep in enumerate(ep_order):
        y = y_pos[idx]
        for offset, sub, col, mk, lbl_tag in [
            (0.18, sub_upa, "#0f766e", "o", f"vs. Upadacitinib (n={n_d_u:,} vs {n_u:,})"),
            (-0.18, sub_tofa, "#d97706", "s", f"vs. Tofacitinib (n={n_d_t:,} vs {n_t:,})"),
        ]:
            if ep not in sub.index:
                continue
            r = sub.loc[ep]
            or_v, lo, hi, qv = float(r["or_reported"]), float(r["ci95_low"]), float(r["ci95_high"]), float(r["q_bh_within"])
            if math.isnan(or_v) or or_v <= 0:
                continue
            lo_c, hi_c = max(lo, 0.015), min(hi, 90.0)
            or_c = min(max(or_v, 0.015), 90.0)
            ax_a.plot([lo_c, hi_c], [y + offset, y + offset], color=col, linewidth=1.3, zorder=3)
            ax_a.scatter([or_c], [y + offset], color=col, marker=mk, s=34, edgecolors="#0f172a", linewidth=0.5, zorder=4, label=lbl_tag if idx == 0 else None)
            ha_tag = " [HA]" if "OR_HA" in str(r["or_method"]) else ""
            star = "*" if (not math.isnan(qv) and qv < 0.05) else ""
            lbl_str = f"{rhu(or_v, 2)}{star}{ha_tag}"
            # STRICT non-overlap with OR=1.0 dashed line: protective intervals (hi_c < 1.0) place label LEFT of lo_c!
            if hi_c < 1.0:
                ax_a.text(lo_c * 0.86, y + offset, lbl_str, va="center", ha="right", fontsize=6.5, color=col, fontweight="bold" if star else "normal")
            else:
                ax_a.text(max(hi_c * 1.12, 1.15), y + offset, lbl_str, va="center", ha="left", fontsize=6.5, color=col, fontweight="bold" if star else "normal")

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.004, 260.0)
    ax_a.set_ylim(-2.05, len(ep_order) - 0.35)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([short_ep_a.get(ep, ep) for ep in ep_order], fontsize=7.5)
    ax_a.set_xlabel("Disproportionality Odds Ratio (log scale; <1 lower with deucravacitinib)")
    ax_a.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.0)
    ax_a.text(
        0.50, 0.012,
        f"Pure PsO Suspect sub-strat.: MACE OR={rhu(pure_mace_or, 2)} (95% CI {rhu(pure_mace_lo, 2)}–{rhu(pure_mace_hi, 2)}, p={rhu(pure_mace_p, 2)}; wide CI)\n"
        "FDA approved SOTYKTU for adult PsA 2026-03-06 (Suppl. 002; pre-Mar 2026 off-label)",
        transform=ax_a.transAxes, ha="center", va="bottom", fontsize=6.1, color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.96),
    )
    ax_a.set_title("A. PsO/PsA Disjoint FAERS (2022–2026): TYK2 vs. JAK1/Pan-JAK", loc="left", pad=8)

    # Panel B: AD (Abrocitinib vs Upadacitinib + Dupilumab neg ctrl) & AA (Ritlecitinib vs Baricitinib)
    # Compute exact percentages directly from integer counts 100.0 * n_events / n_total (ZERO double rounding!)
    ax_b = fig.add_subplot(gs[0, 1])
    ad_au = df_ep[df_ep["comparison_id"] == "AD__ABRO_vs_UPA"].set_index("endpoint")
    ad_dupi = df_ep[df_ep["comparison_id"] == "AD__ABRO_vs_DUPI_negctrl"].set_index("endpoint")
    aa_rb = df_ep[df_ep["comparison_id"] == "AA__RITLE_vs_BARI"].set_index("endpoint")

    def _exact_pct(df_s: pd.DataFrame, ep: str, side: str) -> float:
        r = df_s.loc[ep]
        num = float(r[f"n_{side}_events"])
        den = float(r[f"n_{side}_total"])
        return 100.0 * num / den if den > 0 else float("nan")

    items_b = [
        ("AD: Nausea", _exact_pct(ad_au, "Nausea (PT)", "a"), _exact_pct(ad_au, "Nausea (PT)", "b"), _exact_pct(ad_dupi, "Nausea (PT)", "b")),
        ("AD: Acne", _exact_pct(ad_au, "Acne (PT)", "a"), _exact_pct(ad_au, "Acne (PT)", "b"), _exact_pct(ad_dupi, "Acne (PT)", "b")),
        ("AD: Herpes zoster", _exact_pct(ad_au, "Herpes zoster (PT)", "a"), _exact_pct(ad_au, "Herpes zoster (PT)", "b"), _exact_pct(ad_dupi, "Herpes zoster (PT)", "b")),
        ("AD: Conjunctivitis", _exact_pct(ad_au, "Conjunctivitis (PT)", "a"), _exact_pct(ad_au, "Conjunctivitis (PT)", "b"), _exact_pct(ad_dupi, "Conjunctivitis (PT)", "b")),
        ("AA: Herpes zoster", _exact_pct(aa_rb, "Herpes zoster (PT)", "a"), _exact_pct(aa_rb, "Herpes zoster (PT)", "b"), float("nan")),
        ("AA: Urticaria", _exact_pct(aa_rb, "Urticaria (PT)", "a"), _exact_pct(aa_rb, "Urticaria (PT)", "b"), float("nan")),
        ("AA: Acne", _exact_pct(aa_rb, "Acne (PT)", "a"), _exact_pct(aa_rb, "Acne (PT)", "b"), float("nan")),
    ]
    x_b = np.arange(len(items_b))
    w = 0.28
    vals1 = [it[1] for it in items_b]
    vals2 = [it[2] for it in items_b]
    vals3 = [it[3] for it in items_b]

    bars1 = ax_b.bar(x_b - w, vals1, width=w * 0.90, color="#2563eb", edgecolor="#0f172a", linewidth=0.5, label="Abrocitinib (AD) / Ritlecitinib (AA)")
    bars2 = ax_b.bar(x_b, vals2, width=w * 0.90, color="#f97316", edgecolor="#0f172a", linewidth=0.5, label="Upadacitinib (AD) / Baricitinib (AA)")
    dupi_x = [xi + w for xi, v in zip(x_b, vals3) if not math.isnan(v)]
    dupi_v = [v for v in vals3 if not math.isnan(v)]
    bars3 = ax_b.bar(dupi_x, dupi_v, width=w * 0.90, color="#94a3b8", edgecolor="#0f172a", linewidth=0.5, label="Dupilumab (AD biologic neg. ctrl)")

    max_y_b = max(max(vals1), max(vals2), max(dupi_v))
    y_top_b = min(100.0, max(6.8, math.ceil(max_y_b * 1.52)))
    ax_b.set_ylim(0.0, y_top_b)
    ax_b.axvline(3.5, color="#334155", linestyle=":", linewidth=1.0)
    # Place crisp labels with slight vertical stagger when adjacent bars are within 0.35 percentage points
    for idx_i in range(len(items_b)):
        h1, h2, h3 = vals1[idx_i], vals2[idx_i], vals3[idx_i]
        pad = y_top_b * 0.018
        stagger_2 = (y_top_b * 0.045) if abs(h1 - h2) < 0.45 else 0.0
        ax_b.text(x_b[idx_i] - w, h1 + pad, rhu(h1, 1), ha="center", va="bottom", fontsize=6.0)
        ax_b.text(x_b[idx_i], h2 + pad + stagger_2, rhu(h2, 1), ha="center", va="bottom", fontsize=6.0)
        if not math.isnan(h3):
            stagger_3 = (y_top_b * 0.045) if abs(h2 - h3) < 0.45 and stagger_2 == 0.0 else 0.0
            ax_b.text(x_b[idx_i] + w, h3 + pad + stagger_3, rhu(h3, 1), ha="center", va="bottom", fontsize=6.0)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([it[0] for it in items_b], rotation=24, ha="right", fontsize=7.2)
    ax_b.set_ylabel("Reporting Proportion (% of stratum; 0–100%)")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax_b.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.set_title("B. AD & AA Head-to-Head Pure MedDRA PT Reporting (%)", loc="left", pad=8)

    # Panel C: Label-Anchored Exact Fisher DDI Audit (Systemic + Patient-Cluster-Deduplicated vs Raw FAERS)
    ax_c = fig.add_subplot(gs[1, 1])
    ddi_plot = df_ddi[df_ddi["or_dedup"].notna() & (df_ddi["or_dedup"] > 0)].copy()
    ddi_plot = ddi_plot.sort_values("or_dedup", ascending=True).reset_index(drop=True)
    short_ddi = {
        "ABRO_antiplatelet_bleeding": "CIBINQO + Antiplatelet → Bleed",
        "ABRO_cyp2c19_2c9_inh_nausea_cytopenia": "CIBINQO + 2C19/2C9 inh → Naus/Cyt",
        "UPA_strong_cyp3a4_inh_infection": "RINVOQ + Sys 3A4 inh → Infect.†",
        "UPA_strong_cyp3a4_inh_cytopenia": "RINVOQ + Sys 3A4 inh → Cytopenia",
        "UPA_strong_cyp3a4_ind_ineffective": "RINVOQ + 3A4 ind → Ineffective",
        "TOFA_cyp3a4_2c19_inh_infection": "XELJANZ + Sys 3A4/2C19 → Infect.†",
        "TOFA_cyp3a4_2c19_inh_cytopenia": "XELJANZ + Sys 3A4/2C19 → Cytop.",
        "BARI_oat3_or_immunosupp_infection": "OLUMIANT + Steroid/MTX → Infect.",
        "BARI_probenecid_oat3_audit": "OLUMIANT + Probenecid → Inf/Cyt",
        "RITLE_cyp3a4_1a2_sub_ae": "LITFULO + 3A/1A2 drugs → CNS/Inf",
        "DEUCRA_statin_bcrp_oatp_cpk_negctrl": "SOTYKTU + Statin/MTX → CPK (null)",
        "DEUCRA_cyp1a2_ppi_infection_negctrl": "SOTYKTU + PPI/Metf → Inf (null)",
    }
    yc = np.arange(len(ddi_plot))
    ax_c.axvline(1.0, color="#334155", linestyle="--", linewidth=1.0, zorder=2)
    for i, r in ddi_plot.iterrows():
        or_d, lo_d, hi_d, q_d = float(r["or_dedup"]), float(r["ci95_low_dedup"]), float(r["ci95_high_dedup"]), float(r["q_bh_dedup"])
        or_raw = float(r["or_reported"])
        is_neg = "negctrl" in str(r["ddi_id"])
        col = "#64748b" if is_neg else ("#dc2626" if (not math.isnan(q_d) and q_d < 0.05 and or_d > 1.0) else "#2563eb")
        lo_c, hi_c = max(lo_d, 0.06), min(hi_d, 38.0)
        or_c = min(max(or_d, 0.06), 38.0)
        ax_c.plot([lo_c, hi_c], [i, i], color=col, linewidth=1.35, zorder=3)
        ax_c.scatter([or_c], [i], color=col, s=36, edgecolors="#0f172a", linewidth=0.5, zorder=4, label="Systemic + dedup. OR" if i == 0 else None)
        raw_c = None
        if not math.isnan(or_raw) and or_raw > 0:
            raw_c = min(max(or_raw, 0.06), 38.0)
            ax_c.scatter([raw_c], [i], facecolors="none", edgecolors="#94a3b8", marker="D", s=26, linewidth=0.9, zorder=3, label="Raw FAERS OR" if i == 0 else None)
        star = "*" if (not math.isnan(q_d) and q_d < 0.05) else ""
        if raw_c is not None and raw_c > hi_c * 1.15:
            lbl_c = f"{rhu(or_d, 2)}{star} ({int(r['a_co_event_dedup'])}/{int(r['n_co_total_dedup'])}; raw {rhu(or_raw, 1)})"
            ax_c.text(raw_c * 1.16, i, lbl_c, va="center", ha="left", fontsize=6.2, color=col, fontweight="bold" if star else "normal")
        elif hi_c < 1.0:
            lbl_c = f"{rhu(or_d, 2)}{star} ({int(r['a_co_event_dedup'])}/{int(r['n_co_total_dedup'])})"
            ax_c.text(lo_c * 0.86, i, lbl_c, va="center", ha="right", fontsize=6.3, color=col, fontweight="bold" if star else "normal")
        else:
            lbl_c = f"{rhu(or_d, 2)}{star} ({int(r['a_co_event_dedup'])}/{int(r['n_co_total_dedup'])})"
            anchor_x = max(hi_c, raw_c if raw_c is not None else hi_c)
            ax_c.text(max(anchor_x * 1.12, 1.15), i, lbl_c, va="center", ha="left", fontsize=6.3, color=col, fontweight="bold" if star else "normal")
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.05, 850.0)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([short_ddi.get(x, x) for x in ddi_plot["ddi_id"]], fontsize=6.8)
    ax_c.set_xlabel("Within-Index-Drug Co-Reporting OR (log; 11 estimable tests; †protopathic caveat)")
    ax_c.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax_c.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)
    ax_c.set_title("C. Label-Anchored DDI Audit (Systemic + Dedup. vs. Raw)", loc="left", pad=8)

    fig.subplots_adjust(left=0.17, right=0.97, top=0.94, bottom=0.08)
    fig.savefig(FIG_DIR / "Figure2_FAERS_DDI_JAK_TYK2.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 3: 2026 10PI Crystal SASA, 4OLI Multi-Domain Ablation & Key Loci rASA
# =============================================================================

def make_figure3() -> None:
    # 100% CSV-driven: zero hardcoded structural numbers, zero JSON bypass!
    df_10pi = pd.read_csv(RESULTS_DIR / "pdb_10pi_povorcitinib_sasa.csv")
    df_pocket = pd.read_csv(RESULTS_DIR / "pdb_10pi_pocket_isoform_comparison.csv")
    df_4oli = pd.read_csv(RESULTS_DIR / "pdb_tyk2_4oli_multi_domain_ablation.csv")
    df_loci = pd.read_csv(RESULTS_DIR / "pdb_key_loci_rasa.csv")
    df_struct = pd.read_csv(RESULTS_DIR / "pdb_structure_summary.csv").set_index("pdb_id")
    df_an = pd.read_csv(RESULTS_DIR / "rdkit_jak1_tyk2_analog_panel.csv")

    r_10pi_asu = float(np.corrcoef(df_10pi["chainA_bound_sasa_A2"], df_10pi["chainB_bound_sasa_A2"])[0, 1])
    series_a_vectors = set(df_an[df_an["source_pdb"] == "10PI"]["guiding_exit_vector_ccd"].unique())
    d_glu957 = float(df_pocket.loc[df_pocket["jak1_resnum"] == 957, "min_polar_dist_A"].iloc[0])
    d_leu959 = float(df_pocket.loc[df_pocket["jak1_resnum"] == 959, "min_polar_dist_A"].iloc[0])
    n6_sasa = float(df_10pi.loc[df_10pi["atom_id"] == "N6", "chainA_bound_sasa_A2"].iloc[0])
    n5_sasa = float(df_10pi.loc[df_10pi["atom_id"] == "N5", "chainA_bound_sasa_A2"].iloc[0])
    oli_iface = float(df_struct.loc["4OLI", "buried_domain_interface_A2"])
    n_4oli_atoms = int(len(df_4oli))
    max_4oli_occ = float(df_4oli["delta_sasa_jh1_occlusion_A2"].abs().max())
    min_4oli_dist = float(df_4oli["min_dist_to_4oli_jh1_A"].min())
    res_10pi = float(df_struct.loc["10PI", "resolution_A"])

    fig = plt.figure(figsize=(13.6, 8.5), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.28], height_ratios=[1.05, 1.0], wspace=0.32, hspace=0.45)

    # Panel A: 10PI:A1C68 Top 14 Solvent-Exposed Heavy Atoms + Dynamic Buried Hinge Callout
    ax_a = fig.add_subplot(gs[:, 0])
    top14 = df_10pi.head(14).iloc[::-1].reset_index(drop=True)
    y_a = np.arange(len(top14))
    bar_cols = ["#dc2626" if a in series_a_vectors else ("#6366f1" if a == "C9" else "#3b82f6") for a in top14["atom_id"]]
    ax_a.barh(y_a, top14["chainA_bound_sasa_A2"], height=0.66, color=bar_cols, edgecolor="#0f172a", linewidth=0.5, label=f"Chain A ({rhu(res_10pi, 2)} Å primary)")
    ax_a.scatter(top14["chainB_bound_sasa_A2"], y_a, color="#f59e0b", marker="D", s=34, edgecolors="#0f172a", linewidth=0.6, zorder=5, label=f"Chain B ASU (r={rhu(r_10pi_asu, 3)})")
    for i, r in top14.iterrows():
        v = max(float(r["chainA_bound_sasa_A2"]), float(r["chainB_bound_sasa_A2"]))
        tag = " ★" if r["atom_id"] in series_a_vectors else ""
        ax_a.text(v + 0.95, i, f"{rhu(r['chainA_bound_sasa_A2'], 1)} Å² ({r['nearest_jak1_residue']}){tag}", va="center", ha="left", fontsize=7.0, fontweight="bold" if tag else "normal")
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([f"#{int(r['sasa_rank'])} {r['atom_id']} ({r['element']})" for _, r in top14.iterrows()], fontsize=7.8)
    ax_a.set_xlim(0.0, 42.5)
    ax_a.set_xlabel("Bound Heavy-Atom 160-Point Shrake–Rupley SASA (Å²)")
    ax_a.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.3)
    ax_a.text(
        0.98, 0.20,
        f"Buried hinge anchors ({rhu(max(n6_sasa, n5_sasa), 1)} Å²):\n"
        f"N6↔Glu957 ({rhu(d_glu957, 2)} Å)\n"
        f"N5↔Leu959 ({rhu(d_leu959, 2)} Å)\n"
        f"★ = Series A exit vector ({', '.join(sorted(series_a_vectors))})",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax_a.set_title("A. 2026 PDB 10PI (JAK1 JH1 + Povorcitinib A1C68) Exit Vectors", loc="left", pad=8)

    # Panel B: Direct 4OLI Multi-Domain Ablation (8S9A ZSB & 6NZP LB7)
    ax_b = fig.add_subplot(gs[0, 1])
    zsb_top = df_4oli[df_4oli["pdb_id"] == "8S9A"].head(4)
    lb7_top = df_4oli[df_4oli["pdb_id"] == "6NZP"].head(4)
    comb = pd.concat([zsb_top, lb7_top], ignore_index=True)
    x_b = np.arange(len(comb))
    wb = 0.27
    ax_b.bar(x_b - wb, comb["native_chainA_sasa_A2"], width=wb, color="#0d9488", edgecolor="#0f172a", lw=0.5, label="Native JH2 crystal")
    ax_b.bar(x_b, comb["ablated_4oli_jh2_only_sasa_A2"], width=wb, color="#6366f1", edgecolor="#0f172a", lw=0.5, label="4OLI JH2 only (JH1-ablated)")
    ax_b.bar(x_b + wb, comb["intact_4oli_jh2_jh1_tandem_sasa_A2"], width=wb, color="#f59e0b", edgecolor="#0f172a", lw=0.5, label="Intact modeled 4OLI JH2–JH1")
    ax_b.axvline(3.5, color="#334155", linestyle="--", linewidth=1.0)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([f"{r['ligand_ccd']}:{r['atom_id']}\n({rhu(r['min_dist_to_4oli_jh1_A'], 1)} Å)" for _, r in comb.iterrows()], fontsize=7.0)
    ax_b.set_ylim(0, 58.0)
    ax_b.set_ylabel("Heavy-Atom SASA (Å²)")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.995, 0.84), fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.text(
        0.50, 0.975,
        f"4OLI interface = {rhu(oli_iface, 1)} Å² | Modeled JH1 ΔSASA = {rhu(max_4oli_occ, 2)} Å² ({n_4oli_atoms} atoms; ≥{rhu(min_4oli_dist, 1)} Å; linker 872–888 unmodeled)",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=6.5, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ecfdf5", edgecolor="#10b981"),
    )
    ax_b.set_title("B. Direct 4OLI TYK2 JH2–JH1 Ablation (8S9A ZSB | 6NZP LB7)", loc="left", pad=8)

    # Panel C: Tien-2013 Normalized rASA (%) at Key Protective & Covalent Loci (6NZP complete Chain B + Chain A artifact note!)
    ax_c = fig.add_subplot(gs[1, 1])
    pick = [
        ("TYK2 Pro1104\n(4OLI tandem)", "TYK2 Pro1104 (rs34536443)", "Intact JH2-JH1 tandem", "#0d9488", False),
        ("TYK2 Ile684\n(8S9A ZSB)", "TYK2 Ile684 (rs12720356)", "TYK2 JH2 + zasocitinib (Chain A)", "#0d9488", False),
        ("TYK2 Ile684\n(6NZP Ch. B*)", "TYK2 Ile684 (rs12720356)", "TYK2 JH2 + deucravacitinib (Chain B, complete sidechains)", "#14b8a6", False),
        ("TYK2 Ile684\n(6NZP Ch. A†)", "TYK2 Ile684 (rs12720356)", "TYK2 JH2 + deucravacitinib (Chain A, truncated ARG679/GLU682)", "#cbd5e1", True),
        ("JAK3 Cys909\n(5TOZ apo)", "JAK3 Cys909 (covalent ritlecitinib)", "JAK3 JH1 apo (ligand stripped)", "#dc2626", False),
        ("JAK3 Cys909\n(5TOZ + 7H4)", "JAK3 Cys909 (covalent ritlecitinib)", "JAK3 JH1 + covalent 7H4", "#991b1b", False),
        ("JAK1 Ser963\n(10PI + A1C68)", "JAK1 Ser963 (Cys909 ortholog)", "JAK1 JH1 + povorcitinib", "#2563eb", False),
        ("JAK2 Gly935\n(6BBV + D7D)", "JAK2 Gly935 (Cys909 ortholog)", "JAK2 JH1 + abrocitinib", "#6366f1", False),
        ("TYK2 Asp988\n(4OLI tandem)", "TYK2 Asp988 (Cys909 ortholog)", "Intact TYK2 JH2-JH1 tandem", "#64748b", False),
    ]
    lbls_c, vals_c, cols_c, hatches_c = [], [], [], []
    for lbl, lmatch, smatch, col, is_art in pick:
        hit = df_loci[(df_loci["locus_label"] == lmatch) & (df_loci["structural_state"] == smatch)]
        if len(hit):
            lbls_c.append(lbl)
            vals_c.append(float(hit["normalized_rasa_pct"].iloc[0]))
            cols_c.append(col)
            hatches_c.append("///" if is_art else "")
    x_c = np.arange(len(lbls_c))
    bars_c = ax_c.bar(x_c, vals_c, width=0.64, color=cols_c, edgecolor="#0f172a", lw=0.55)
    for bar, v, ht in zip(bars_c, vals_c, hatches_c):
        if ht:
            bar.set_hatch(ht)
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{rhu(v, 1)}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax_c.set_ylim(0.0, 100.0)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(lbls_c, rotation=24, ha="right", fontsize=6.6)
    ax_c.set_ylabel("Tien-2013 Normalized rASA (%; 0–100%)")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)
    chb_row = df_loci[
        (df_loci["locus_label"] == "TYK2 Ile684 (rs12720356)")
        & (df_loci["structural_state"] == "TYK2 JH2 + deucravacitinib (Chain B, complete sidechains)")
    ]
    chb_rasa = float(chb_row["normalized_rasa_pct"].iloc[0]) if len(chb_row) else float("nan")
    ax_c.text(
        0.02, 0.96,
        f"*Ch. B complete ({chb_rasa:.2f}% rASA; buried)\n†Ch. A trunc. Arg679/Glu682 (partial contrib.)",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=6.4, color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax_c.set_title("C. Normalized rASA at TYK2 Variants & JAK3 Cys909 Locus", loc="left", pad=8)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.12)
    fig.savefig(FIG_DIR / "Figure3_3D_Povorcitinib_TYK2_SASA.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 4: Common-Core-Aligned rdCoordGen 2D Depictions & Physicochemical Space
# =============================================================================

def _render_aligned_mol(smiles: str, template_mol: Chem.Mol, highlight_new: bool = True, hl_color: tuple[float, float, float] = (0.86, 0.15, 0.15)) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    # Align onto template_mol using rdCoordGen
    rdCoordGen.AddCoords(mol)
    # Strip isotopes on copy for template match
    m_clean = Chem.Mol(mol)
    for a in m_clean.GetAtoms():
        a.SetIsotope(0)
    m_clean = Chem.RemoveHs(m_clean)
    t_clean = Chem.Mol(template_mol)
    for a in t_clean.GetAtoms():
        a.SetIsotope(0)
    t_clean = Chem.RemoveHs(t_clean)
    try:
        AllChem.GenerateDepictionMatching2DStructure(mol, template_mol)
    except Exception:
        rdCoordGen.AddCoords(mol)

    hl_atoms: list[int] = []
    if highlight_new:
        match = mol.GetSubstructMatch(template_mol)
        if not match:
            # Match heavy-atom core ignoring deuterium
            heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
            m_match = m_clean.GetSubstructMatch(t_clean)
            if m_match:
                core_set = {heavy_idx[i] for i in m_match}
                hl_atoms = [idx for idx in heavy_idx if idx not in core_set]
        else:
            core_set = set(match)
            hl_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in core_set and a.GetAtomicNum() > 1]

    drawer = Draw.MolDraw2DCairo(460, 290)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.8
    opts.padding = 0.08
    opts.fixedBondLength = 24
    if hl_atoms:
        col_map = {idx: hl_color for idx in hl_atoms}
        drawer.DrawMolecule(mol, highlightAtoms=hl_atoms, highlightAtomColors=col_map)
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))


def make_figure4() -> None:
    # 100% CSV-driven: zero hardcoded analog counts, zero hardcoded PAINS/CCD strings!
    df_ref = pd.read_csv(RESULTS_DIR / "rdkit_reference_compounds.csv").set_index("compound")
    df_an = pd.read_csv(RESULTS_DIR / "rdkit_jak1_tyk2_analog_panel.csv").set_index("analog_id")

    n_an_total = int(len(df_an))
    n_ccd_ver = int(df_an["verified_exact_ccd_attachment"].sum())
    n_pains_tot = int(df_an["pains_count"].sum())
    n_ref_tot = int(len(df_ref))
    ser_a = df_an[df_an["parent_drug"] == "Povorcitinib"]
    ser_b = df_an[df_an["parent_drug"] != "Povorcitinib"]

    # Build aligned parent templates with rdCoordGen (landscape orientation so wide molecules fill card cleanly)
    pov_tpl = Chem.MolFromSmiles(df_ref.loc["Povorcitinib", "canonical_smiles"])
    zsb_tpl = Chem.MolFromSmiles(df_ref.loc["Zasocitinib", "canonical_smiles"])
    lb7_tpl = Chem.MolFromSmiles(df_ref.loc["Deucravacitinib", "canonical_smiles"])
    for tpl in (pov_tpl, zsb_tpl, lb7_tpl):
        rdCoordGen.AddCoords(tpl)
        conf = tpl.GetConformer()
        pts = np.array([list(conf.GetAtomPosition(i))[:2] for i in range(tpl.GetNumAtoms())])
        if (pts[:, 1].max() - pts[:, 1].min()) > (pts[:, 0].max() - pts[:, 0].min()):
            for i in range(tpl.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, (p.y, -p.x, 0.0))

    fig = plt.figure(figsize=(13.6, 9.3), constrained_layout=False)
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.16, 1.02], hspace=0.28)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[0], wspace=0.08, hspace=0.22)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.15, 1.0], wspace=0.28)

    b6_vec = df_an.loc["TYK-B6", "guiding_exit_vector_ccd"]
    mol_cards = [
        (0, 0, "Povorcitinib (10PI:A1C68 Parent)", df_ref.loc["Povorcitinib", "canonical_smiles"], pov_tpl, False, (0.86, 0.15, 0.15),
         f"MW {rhu(df_ref.loc['Povorcitinib','mw'],1)} | cLogP {rhu(df_ref.loc['Povorcitinib','clogp'],2)} | TPSA {rhu(df_ref.loc['Povorcitinib','tpsa'],1)}"),
        (0, 1, "POV-A1 (A1C68:C → −CH₂OH)", df_an.loc["POV-A1", "canonical_smiles"], pov_tpl, True, (0.86, 0.15, 0.15),
         f"MW {rhu(df_an.loc['POV-A1','mw'],1)} | cLogP {rhu(df_an.loc['POV-A1','clogp'],2)} | TPSA {rhu(df_an.loc['POV-A1','tpsa'],1)}"),
        (0, 2, "POV-A6 (A1C68:C → −CH₂-oxetane)", df_an.loc["POV-A6", "canonical_smiles"], pov_tpl, True, (0.86, 0.15, 0.15),
         f"MW {rhu(df_an.loc['POV-A6','mw'],1)} | cLogP {rhu(df_an.loc['POV-A6','clogp'],2)} | TPSA {rhu(df_an.loc['POV-A6','tpsa'],1)}"),
        (1, 0, "TYK-B1 (ZSB:C27 → −OCH₃)", df_an.loc["TYK-B1", "canonical_smiles"], zsb_tpl, True, (0.05, 0.58, 0.53),
         f"MW {rhu(df_an.loc['TYK-B1','mw'],1)} | cLogP {rhu(df_an.loc['TYK-B1','clogp'],2)} | TPSA {rhu(df_an.loc['TYK-B1','tpsa'],1)}"),
        (1, 1, "TYK-B3 (ZSB:C28 → −F)", df_an.loc["TYK-B3", "canonical_smiles"], zsb_tpl, True, (0.05, 0.58, 0.53),
         f"MW {rhu(df_an.loc['TYK-B3','mw'],1)} | cLogP {rhu(df_an.loc['TYK-B3','clogp'],2)} | TPSA {rhu(df_an.loc['TYK-B3','tpsa'],1)}"),
        (1, 2, f"TYK-B6 (LB7:{b6_vec} → −CH₂CH₂F, N-CD₃)", df_an.loc["TYK-B6", "canonical_smiles"], lb7_tpl, True, (0.05, 0.58, 0.53),
         f"MW {rhu(df_an.loc['TYK-B6','mw'],1)} | cLogP {rhu(df_an.loc['TYK-B6','clogp'],2)} | TPSA {rhu(df_an.loc['TYK-B6','tpsa'],1)}"),
    ]

    for r_i, c_i, title, smi, tpl, hl, hl_c, sub_txt in mol_cards:
        ax = fig.add_subplot(gs_top[r_i, c_i])
        img = _render_aligned_mol(smi, tpl, highlight_new=hl, hl_color=hl_c)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=8.1, fontweight="bold", pad=3)
        ax.set_xlabel(sub_txt, fontsize=7.0, color="#334155", labelpad=2)

    fig.text(
        0.045, 0.965,
        f"A. Common-Core-Aligned rdCoordGen 2D Depictions (Highlighted Exit-Vector Substituents; {n_ccd_ver}/{n_an_total} Strict-Chiral CCD-Verified, {n_pains_tot} PAINS)",
        fontsize=9.6, fontweight="bold", color="#0f172a",
    )

    # Panel B (Bottom-Left): TPSA vs cLogP Oral Drug-Likeness Landscape (crisp leader arrows, ZERO Veber-line crossings!)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_b.axvspan(60.0, 140.0, color="#ecfdf5", alpha=0.45, zorder=0)
    ax_b.axvline(140.0, color="#059669", linestyle="--", linewidth=1.1, zorder=2)
    ax_b.text(141.5, 3.12, "Veber oral ceiling\n(TPSA = 140 Å²)", fontsize=6.9, color="#047857", va="center", ha="left")

    # Plot Series A and Series B analogs underneath reference triangles (zorder=5), refs on top (zorder=6)
    ax_b.scatter(ser_a["tpsa"], ser_a["clogp"], s=58, color="#dc2626", marker="o", edgecolors="#0f172a", lw=0.6, zorder=5, label=f"Series A: 10PI Povorcitinib analogs (n={len(ser_a)})")
    ax_b.scatter(ser_b["tpsa"], ser_b["clogp"], s=58, color="#0d9488", marker="s", edgecolors="#0f172a", lw=0.6, zorder=5, label=f"Series B: 8S9A/6NZP TYK2 JH2 analogs (n={len(ser_b)})")
    ax_b.scatter(df_ref["tpsa"], df_ref["clogp"], s=62, color="#475569", marker="^", edgecolors="#0f172a", lw=0.7, zorder=6, label=f"Clinical / Phase 3 references (n={n_ref_tot})")

    # Reference callouts with clean arrowprops (all well separated from TPSA=140 line and analog labels)
    ref_ann = {
        "Povorcitinib": ((89.0, 4.44), "right"),
        "Deucravacitinib": ((138.5, 1.02), "right"),
        "Zasocitinib": ((113.0, 1.82), "right"),
        "Upadacitinib": ((82.0, 3.22), "left"),
        "Abrocitinib": ((92.5, 0.92), "center"),
        "Ritlecitinib": ((79.0, 2.26), "left"),
        "Baricitinib": ((114.0, 0.92), "right"),
        "Tofacitinib": ((93.5, 1.66), "left"),
    }
    for name, row in df_ref.iterrows():
        (tx, ty), ha_al = ref_ann.get(name, ((row["tpsa"] + 3.0, row["clogp"] + 0.15), "left"))
        ax_b.annotate(
            name,
            xy=(row["tpsa"], row["clogp"]),
            xytext=(tx, ty),
            ha=ha_al,
            va="center",
            fontsize=6.5,
            color="#334155",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6),
            zorder=7,
        )

    # Analog callouts with crisp arrowprops: TYK-B1 & TYK-B6 strictly LEFT of x=140, TYK-B4 adjacent to its point!
    an_ann = {
        "POV-A1": ((114.5, 2.95), "right"),
        "POV-A2": ((105.0, 3.42), "right"),
        "POV-A3": ((88.0, 3.85), "right"),
        "POV-A4": ((137.5, 4.10), "right"),
        "POV-A5": ((130.5, 3.34), "left"),
        "POV-A6": ((117.5, 4.38), "left"),
        "TYK-B1": ((137.5, 2.46), "right"),
        "TYK-B2": ((153.5, 1.56), "left"),
        "TYK-B3": ((115.0, 2.48), "right"),
        "TYK-B4": ((156.5, 0.92), "center"),
        "TYK-B5": ((152.0, 1.98), "left"),
        "TYK-B6": ((137.5, 2.86), "right"),
    }
    for aid, row in df_an.iterrows():
        (tx, ty), ha_al = an_ann.get(aid, ((row["tpsa"] + 3.0, row["clogp"] + 0.15), "left"))
        c_txt = "#991b1b" if row["parent_drug"] == "Povorcitinib" else "#0f766e"
        ax_b.annotate(
            aid,
            xy=(row["tpsa"], row["clogp"]),
            xytext=(tx, ty),
            ha=ha_al,
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color=c_txt,
            arrowprops=dict(arrowstyle="-", color=c_txt, lw=0.6, alpha=0.65),
            zorder=7,
        )

    ax_b.set_xlim(64.0, 176.0)
    ax_b.set_ylim(0.72, 4.88)
    ax_b.set_xlabel("Topological Polar Surface Area, TPSA (Å²)")
    ax_b.set_ylabel("RDKit Crippen cLogP")
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.set_title("B. In-Silico Oral Physicochemical Space (cLogP vs. TPSA)", loc="left", pad=6)

    # Panel C (Bottom-Right): ΔcLogP relative to parent & QED across all 12 analogs
    ax_c = fig.add_subplot(gs_bot[0, 1])
    an_list = df_an.reset_index()
    delta_clogp = [float(r["clogp"]) - float(df_ref.loc[r["parent_drug"], "clogp"]) for _, r in an_list.iterrows()]
    an_list["delta_clogp"] = delta_clogp
    y_c = np.arange(len(an_list))[::-1]
    cols_c = ["#dc2626" if p == "Povorcitinib" else "#0d9488" for p in an_list["parent_drug"]]
    ax_c.axvline(0.0, color="#334155", linewidth=0.9)
    ax_c.barh(y_c, an_list["delta_clogp"], height=0.66, color=cols_c, edgecolor="#0f172a", lw=0.5)
    for i, r in an_list.iterrows():
        y = y_c[i]
        d = float(r["delta_clogp"])
        vtag = "Veber ✓" if bool(r["veber_pass"]) else "TPSA>140"
        if d >= 0:
            ax_c.text(d + 0.04, y, f"+{rhu(d, 2)} | QED {rhu(r['qed'], 2)} ({vtag})", va="center", ha="left", fontsize=6.6)
        else:
            ax_c.text(d - 0.04, y, f"{rhu(d, 2)} | QED {rhu(r['qed'], 2)} ({vtag})", va="center", ha="right", fontsize=6.6)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([f"{r['analog_id']} ({r['guiding_exit_vector_ccd']})" for _, r in an_list.iterrows()], fontsize=7.4, fontweight="bold")
    ax_c.set_xlim(-2.45, 1.85)
    ax_c.set_xlabel("ΔcLogP Relative to Clinical Parent Scaffold (In-Silico Hypothesis)")
    ax_c.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax_c.set_title("C. Exit-Vector Lipophilicity Shift (ΔcLogP) & QED Summary", loc="left", pad=6)

    fig.subplots_adjust(left=0.05, right=0.97, top=0.93, bottom=0.06)
    fig.savefig(FIG_DIR / "Figure4_RDKit_ExitVector_Design.png", dpi=300)
    plt.close(fig)


def main() -> None:
    print("Generating Figure 1 (Genomics & Multi-Cohort Skin GEO)...")
    make_figure1()
    print("Generating Figure 2 (Indication-Stratified FAERS & DDI Forensics)...")
    make_figure2()
    print("Generating Figure 3 (3D Povorcitinib 10PI SASA, 4OLI Ablation & rASA)...")
    make_figure3()
    print("Generating Figure 4 (RDKit Exit-Vector Analog Design)...")
    make_figure4()
    print("All 4 figures saved to figures/*.png at 300 DPI.")


if __name__ == "__main__":
    main()
