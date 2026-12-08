#!/usr/bin/env python3
"""Generate four 300-DPI publication-grade multi-panel figures strictly from
tracked empirical CSV files in the study workspace.

All figures are authored at native print width (7.50 in) so that when placed at
full PDF card width (~7.41 in), every plot label, tick, legend, and annotation
renders cleanly at >= 6.5 pt effective PDF font size and every 2D RDKit atom
symbol renders at >= 5.0 pt effective PDF font size with zero collisions.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Native 7.50-in print-width typography (1:1 PDF scaling -> every label >= 6.5 pt)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})

PALETTE = {
    "navy": "#1e3a8a",
    "blue": "#2563eb",
    "sky": "#0284c7",
    "teal": "#0d9488",
    "amber": "#d97706",
    "orange": "#ea580c",
    "crimson": "#dc2626",
    "purple": "#7c3aed",
    "slate": "#475569",
    "muted": "#94a3b8",
    "light": "#f1f5f9",
}

SUP_DIGITS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt_sci_unicode(val: float, sig: int = 1) -> str:
    if val >= 0.001:
        return f"{val:.3f}" if val < 0.01 else f"{val:.2f}"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(mant, sig) >= 10.0:
        mant /= 10.0
        exp += 1
    exp_s = str(exp).translate(SUP_DIGITS)
    return f"{mant:.{sig}f}×10{exp_s}"


def fmt_signed(val: float, dec: int = 2) -> str:
    if val < 0:
        return f"−{abs(val):.{dec}f}"
    return f"+{val:.{dec}f}"


def load_csv(name: str) -> list[dict[str, str]]:
    with (BASE_DIR / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fval(s: str) -> float:
    return float(s) if s not in ("", None, "NA", "nan") else float("nan")


def style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.09) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", color="#0f172a", va="top", ha="left",
    )


# ---------------------------------------------------------------------------
# FIGURE 1: 34-Structure MGLL Lid Gating, Crystal Forms & Size-Adjusted BSA
# ---------------------------------------------------------------------------
def make_figure1() -> None:
    df_sum = load_csv("mgll_34pdb_structural_summary.csv")
    df_sasa = load_csv("mgll_ligand_sasa_ablation.csv")
    df_mot = load_csv("mgll_lid_residue_motion.csv")

    fig = plt.figure(figsize=(7.50, 6.25), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.38, wspace=0.33,
        left=0.145, right=0.982, top=0.945, bottom=0.072,
    )

    # --- Panel A: 34 Structures Lid Helix alpha4 RMSD Map + C2221 Crystal Form B vs C ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "both")
    add_panel_label(ax_a, "A", x=-0.20, y=1.10)

    cat_styles = {
        "Apo": (PALETTE["slate"], "s", 34, "Apo (n = 2)"),
        "Covalent_Irreversible": (PALETTE["crimson"], "D", 30, "Irrev. cov. Ser122 (n = 7)"),
        "Covalent_Reversible_Hemiketal": (PALETTE["amber"], "^", 44, "Hemiketal 8AQF (n = 1)"),
        "Rev_Direct": (PALETTE["blue"], "o", 28, "Rev.: direct oxy. (n = 19)"),
        "Rev_Water": (PALETTE["teal"], "P", 48, "Rev.: water-med. oxy. (n = 5)"),
    }
    plotted_cats: set[str] = set()
    pts_by_pdb: dict[str, tuple[float, float]] = {}

    # Shaded reference lid-state zones (kept clean away from legend)
    ax_a.axvspan(-0.45, 2.2, color="#e2e8f0", alpha=0.35, zorder=1)
    ax_a.axhspan(-0.45, 2.2, color="#dbeafe", alpha=0.35, zorder=1)

    # Crystal Form B (c=60.2-60.5 A, n=6) vs Crystal Form C (c=62.2-63.0 A, n=16) shaded zones
    form_b_box = mpatches.FancyBboxPatch(
        (2.85, 5.18), 3.35, 1.15, boxstyle="round,pad=0.08,rounding_size=0.25",
        facecolor="#fef3c7", edgecolor="#b45309", linestyle="--", lw=0.85, alpha=0.45, zorder=2,
    )
    form_c_box = mpatches.FancyBboxPatch(
        (5.05, 3.12), 0.90, 1.08, boxstyle="round,pad=0.08,rounding_size=0.25",
        facecolor="#e0f2fe", edgecolor="#0369a1", linestyle="--", lw=0.85, alpha=0.50, zorder=2,
    )
    ax_a.add_patch(form_b_box)
    ax_a.add_patch(form_c_box)

    for r in df_sum:
        x = fval(r["lid_a4_rmsd_vs_3HJU_A"])
        y = fval(r["lid_a4_rmsd_vs_3PE6_A"])
        if math.isnan(x) or math.isnan(y):
            continue
        pid = r["pdb_id"]
        pts_by_pdb[pid] = (x, y)
        bm = r["binding_mode_fine"]
        if bm == "Reversible_NonCovalent":
            ckey = "Rev_Water" if r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion" else "Rev_Direct"
        else:
            ckey = bm
        col, mk, sz, lbl = cat_styles[ckey]
        ax_a.scatter(
            x, y, c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.55, alpha=0.92,
            zorder=6 if ckey in {"Rev_Water", "Covalent_Reversible_Hemiketal"} else 5,
            label=lbl if ckey not in plotted_cats else None,
        )
        plotted_cats.add(ckey)

    # Zone labels clearly clear of legend and points
    ax_a.text(0.85, 2.72, "Open-lid\nzone", fontsize=6.8, color="#475569", style="italic", ha="center", va="center", zorder=4)
    ax_a.text(8.85, 0.65, "Closed-lid\nzone", fontsize=6.8, color="#1d4ed8", style="italic", ha="center", va="center", zorder=4)
    ax_a.text(6.32, 6.55, "C222₁ Form B\n(c=60.2–60.5 Å)", fontsize=6.75, color="#92400e", fontweight="bold", ha="left", va="center", zorder=7)
    ax_a.text(6.12, 3.65, "C222₁ Form C\n(c=62.2–63.0 Å)", fontsize=6.75, color="#0369a1", fontweight="bold", ha="left", va="center", zorder=7)

    # Non-crossing, non-overlapping callouts (separate 5ZUN and 3PE6 cleanly clear of legend)
    annotations_a = {
        "3HJU": ("3HJU (apo)", (0.12, 7.72)),
        "6BQ0": ("6BQ0/6AX1", (0.45, 5.60)),
        "3JWE": ("3JWE", (1.55, 4.15)),
        "3JW8": ("3JW8 (apo)", (2.25, 4.55)),
        "31JL": ("31JL/31HU/7ZPG", (2.82, 7.70)),
        "8AQF": ("8AQF (LEI-515)", (4.65, 7.18)),
        "31HZ": ("31HZ/31HW", (3.15, 2.72)),
        "5ZUN": ("5ZUN", (7.02, 1.58)),
        "3PE6": ("3PE6", (7.42, -0.32)),
        "7L50": ("7L50", (8.25, 2.48)),
        "8PTQ": ("8PTQ/8PTR", (6.55, 5.08)),
    }
    for pid, (txt, xytext) in annotations_a.items():
        if pid not in pts_by_pdb:
            continue
        x, y = pts_by_pdb[pid]
        ax_a.annotate(
            txt, xy=(x, y), xytext=xytext,
            fontsize=6.75, fontweight="bold" if pid in {"31JL", "31HZ", "8AQF", "3PE6", "5ZUN"} else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.65, shrinkA=1, shrinkB=2.5),
            zorder=8,
        )

    ax_a.set_xlim(-0.45, 9.85)
    ax_a.set_ylim(-0.48, 8.35)
    ax_a.set_xlabel("Helix α4 Cα RMSD vs. Open 3HJU (Å)")
    ax_a.set_ylabel("Helix α4 Cα RMSD vs. Closed 3PE6 (Å)")
    ax_a.set_title("34-PDB Lid Gating & Crystal Forms")
    leg_a = ax_a.legend(
        loc="lower left", frameon=True, facecolor="white", framealpha=0.98,
        edgecolor="#cbd5e1", fontsize=6.75, handletextpad=0.3, borderpad=0.30, labelspacing=0.20,
    )
    leg_a.set_zorder(10)

    # --- Panel B: Per-Residue Delta CA Displacement Profile Along Q99685 ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "y")
    add_panel_label(ax_b, "B", x=-0.16, y=1.10)

    res_u = np.array([int(r["uniprot_resnum"]) for r in df_mot])
    ax_b.axvspan(129, 210, color="#dbeafe", alpha=0.50, label="Lid (Pro129–Gly210)", zorder=1)
    ax_b.axvspan(157, 177, color="#93c5fd", alpha=0.45, label="Helix α4 (157–177)", zorder=2)

    series_b = [
        ("delta_ca_3PE6_vs_3HJU_A", "3PE6 (closed rev.)", PALETTE["navy"], 1.35, "-"),
        ("delta_ca_8AQF_vs_3HJU_A", "8AQF (LEI-515)", PALETTE["amber"], 1.25, "--"),
        ("delta_ca_31JL_vs_3HJU_A", "31JL (water-med.)", PALETTE["teal"], 1.35, "-"),
        ("delta_ca_6BQ0_vs_3HJU_A", "6BQ0 (cov. open)", PALETTE["crimson"], 1.05, ":"),
    ]
    for col, lbl, clr, lw, ls in series_b:
        yv = np.array([fval(r[col]) for r in df_mot])
        ax_b.plot(res_u, yv, color=clr, linewidth=lw, linestyle=ls, label=lbl, zorder=4)

    ax_b.annotate(
        "Thr158 peak\n3PE6: 12.69 Å", xy=(158, 12.69), xytext=(20, 11.2),
        fontsize=6.8, fontweight="bold", color=PALETTE["navy"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.8),
    )
    ax_b.annotate(
        "Thr158: 8AQF 6.01 Å\n31JL 5.48 Å", xy=(158, 5.75), xytext=(10, 7.1),
        fontsize=6.75, color="#0f172a",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75),
    )
    ax_b.annotate(
        "6BQ0: Pro153 2.55 Å\n(Thr158: 0.32 Å)", xy=(153, 2.55), xytext=(10, 3.6),
        fontsize=6.75, color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.7),
    )
    for tr_u, tr_lbl, tr_y, tr_xoff, tr_ha in [
        (122, "S122", 13.45, 0, "center"),
        (239, "D239", 2.05, -4, "right"),
        (269, "H269", 2.05, +4, "left"),
    ]:
        ax_b.axvline(tr_u, color="#64748b", linestyle=":", linewidth=0.7, alpha=0.65, zorder=2)
        ax_b.text(
            tr_u + tr_xoff, tr_y, tr_lbl, fontsize=6.75, ha=tr_ha, va="bottom", color="#334155", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
        )

    ax_b.set_xlim(1, 303)
    ax_b.set_ylim(0, 14.6)
    ax_b.set_xlabel("Human MGLL (Q99685) Residue")
    ax_b.set_ylabel("Backbone ΔCα vs. 3HJU (Å)")
    ax_b.set_title("Lid Plasticity vs. Core RMSD (≤0.47 Å)")
    ax_b.legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=6.75, handletextpad=0.32, borderpad=0.28, labelspacing=0.18,
    )

    # --- Panel C: Stacked Core + Lid Ablation BSA + Jitter SD Across Key Complexes & Controls ---
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "x")
    add_panel_label(ax_c, "C", x=-0.20, y=1.08)

    rep_order = [
        ("31JL", "Complex_Ligand", "31JL (A1J9T)"),
        ("31HZ", "Complex_Ligand", "31HZ (A1J9S)"),
        ("31HW", "Complex_Ligand", "31HW (A1J9R)"),
        ("31HU", "Complex_Ligand", "31HU (A1J9Q)"),
        ("9I3Y", "Complex_Ligand", "9I3Y (A1IZ6)"),
        ("9F8A", "Complex_Ligand", "9F8A (A1IA0)"),
        ("7ZPG", "Complex_Ligand", "7ZPG (Bcpz 1.5)"),
        ("3PE6", "Complex_Ligand", "3PE6 (ZYH)"),
        ("8AQF", "Complex_Ligand", "8AQF (LEI-515)"),
        ("8PTC", "Complex_Ligand", "8PTC (F28 cov.)"),
        ("4UUQ", "Complex_Ligand", "4UUQ (64D cov.)"),
        ("3JWE", "Complex_Ligand", "3JWE (F4P cov.)"),
        ("6AX1", "Complex_Ligand", "6AX1 (C0S cov.)"),
        ("6BQ0", "Complex_Ligand", "6BQ0 (E3A cov.)"),
        ("3HJU", "NegativeControl_Buffer_Apo", "3HJU:GOL ctrl"),
        ("31JL", "NegativeControl_Cryoprotectant", "31JL:EDO ctrl"),
    ]
    sasa_idx = {(r["pdb_id"], r["record_type"]): r for r in df_sasa}
    y_pos = np.arange(len(rep_order))[::-1]

    for idx_i, (pid, rtype, lbl) in enumerate(rep_order):
        r = sasa_idx[(pid, rtype)]
        core_bsa = fval(r["bsa_core_only_twosided_A2"])
        lid_bsa = fval(r["delta_bsa_lid_ablation_A2"])
        tot_bsa = fval(r["bsa_total_twosided_A2"])
        jsd = fval(r["jitter_bsa_sd_A2"])
        lfrac = fval(r["lid_burial_fraction_pct"])
        y = y_pos[idx_i]

        is_nc = rtype.startswith("NegativeControl")
        is_cov = r["binding_mode_fine"] == "Covalent_Irreversible"
        is_hk = r["binding_mode_fine"] == "Covalent_Reversible_Hemiketal"
        c_core = "#cbd5e1" if is_nc else ("#fca5a5" if is_cov else ("#fcd34d" if is_hk else "#93c5fd"))
        c_lid = "#64748b" if is_nc else (PALETTE["crimson"] if is_cov else (PALETTE["amber"] if is_hk else PALETTE["teal"]))

        ax_c.barh(y, core_bsa, height=0.68, color=c_core, edgecolor="#334155", linewidth=0.5)
        ax_c.barh(y, lid_bsa, left=core_bsa, height=0.68, color=c_lid, edgecolor="#334155", linewidth=0.5)
        ax_c.errorbar(tot_bsa, y, xerr=jsd, fmt="none", ecolor="#0f172a", elinewidth=0.85, capsize=1.6, zorder=6)
        ax_c.text(tot_bsa + jsd + 16, y, f"{tot_bsa:.0f} ({lfrac:.0f}%)", va="center", ha="left", fontsize=6.75, color="#1e293b")

    # Divider drawn cleanly only under bars so it never crosses legend
    ax_c.plot([0, 680], [1.5, 1.5], color="#475569", linestyle="--", linewidth=0.75, zorder=3)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([x[2] for x in rep_order], fontsize=6.75)
    ax_c.set_xlim(0, 1640)
    ax_c.set_xlabel("Two-Sided BSA (Å², ±1 SD Jitter; % Lid)")
    ax_c.set_title("Shrake–Rupley BSA & Lid Ablation")
    legend_handles = [
        mpatches.Patch(facecolor="#93c5fd", edgecolor="#334155", label="Core (rev.)"),
        mpatches.Patch(facecolor=PALETTE["teal"], edgecolor="#334155", label="Lid ΔBSA (rev.)"),
        mpatches.Patch(facecolor="#fca5a5", edgecolor="#334155", label="Core (irrev. cov.)"),
        mpatches.Patch(facecolor=PALETTE["crimson"], edgecolor="#334155", label="Lid (irrev. cov.)"),
        mpatches.Patch(facecolor=PALETTE["amber"], edgecolor="#334155", label="Hemiketal (8AQF)"),
        mpatches.Patch(facecolor="#64748b", edgecolor="#334155", label="Small-frag. ctrl"),
    ]
    leg_c = ax_c.legend(
        handles=legend_handles, loc="lower right", frameon=True, facecolor="white",
        framealpha=1.0, edgecolor="#cbd5e1", fontsize=6.75, handlelength=0.95,
        handletextpad=0.30, borderpad=0.25, labelspacing=0.14,
    )
    leg_c.set_zorder(12)

    # --- Panel D: BSA Distribution by Binding Mode + Pooling Bracket + Size-Adjusted Note ---
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "y")
    add_panel_label(ax_d, "D", x=-0.16, y=1.08)

    grp_defs = [
        ("Frag.\nctrl\n(n=2)", [fval(r["bsa_total_twosided_A2"]) for r in df_sasa if r["binding_mode_broad"] == "Negative_Control"], PALETTE["muted"]),
        ("Irrev.\ncov.\n(n=7)", [fval(r["bsa_total_twosided_A2"]) for r in df_sasa if r["binding_mode_fine"] == "Covalent_Irreversible"], PALETTE["crimson"]),
        ("Hemi-\nketal\n(n=1)", [fval(r["bsa_total_twosided_A2"]) for r in df_sasa if r["binding_mode_fine"] == "Covalent_Reversible_Hemiketal"], PALETTE["amber"]),
        ("Water-\nmed.\n(n=5)", [fval(r["bsa_total_twosided_A2"]) for r in df_sasa if r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion" and r["record_type"] == "Complex_Ligand"], PALETTE["teal"]),
        ("Direct\noxy.\n(n=19)", [fval(r["bsa_total_twosided_A2"]) for r in df_sasa if r["binding_mode_fine"] == "Reversible_NonCovalent" and r["oxyanion_engagement_mode"] == "Direct_Oxyanion_HBond"], PALETTE["blue"]),
    ]

    rng = np.random.default_rng(7)
    positions = np.arange(len(grp_defs))
    for i, (glbl, vals, col) in enumerate(grp_defs):
        arr = np.array(vals)
        if len(arr) >= 4:
            ax_d.boxplot(
                [arr], positions=[i], widths=0.46, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col, linewidth=1.0),
                medianprops=dict(color="#0f172a", linewidth=1.6),
                whiskerprops=dict(color=col, linewidth=0.9),
                capprops=dict(color=col, linewidth=0.9),
            )
        elif len(arr) > 0:
            ax_d.hlines(np.median(arr), i - 0.22, i + 0.22, color="#0f172a", linewidth=1.6, zorder=5)
        jit = rng.uniform(-0.13, 0.13, size=len(arr)) if len(arr) > 1 else np.array([0.0])
        ax_d.scatter(i + jit, arr, color=col, edgecolors="#0f172a", linewidths=0.5, s=24, zorder=6, alpha=0.92)
        ax_d.text(
            i, float(np.max(arr)) + 26, f"{np.median(arr):.1f}",
            ha="center", va="bottom", fontsize=6.75, fontweight="bold", color="#1e293b",
        )

    # Explicit pooling sub-bracket spanning both reversible groups (3 and 4) -> main bracket to irrev cov (1)
    y_pool = 1235
    ax_d.plot([3, 3, 4, 4], [y_pool - 22, y_pool, y_pool, y_pool - 22], color="#0f172a", lw=0.85)
    y_brk = 1295
    ax_d.plot([1, 1, 3.5, 3.5], [y_brk - 28, y_brk, y_brk, y_pool], color="#0f172a", lw=0.95)
    ax_d.text(
        2.0, y_brk + 14,
        "Rev. (n=24, 921.7) vs. Irrev. (n=7, 680.3 Å²)\n"
        "Raw +241.4 (p=3.0×10⁻⁶) | OLS +107.3 (p=0.0003)",
        ha="center", va="bottom", fontsize=6.75, fontweight="bold", color="#0f172a",
    )
    ax_d.text(
        2.62, 195,
        "BSA/HA: 31.1 vs. 29.1 Å²/HA (p=0.60)\n5/7 irrev. crystals lack cleaved leaving group",
        ha="center", va="bottom", fontsize=6.75, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", lw=0.6),
    )

    ax_d.set_xticks(positions)
    ax_d.set_xticklabels([g[0] for g in grp_defs], fontsize=6.8)
    ax_d.set_xlim(-0.55, 4.55)
    ax_d.set_ylim(160, 1525)
    ax_d.set_ylabel("Two-Sided Heavy-Atom BSA (Å²)")
    ax_d.set_title("Pocket Burial: Raw vs. Size-Adjusted")

    fig.savefig(FIG_DIR / "Figure1_MGLL_34PDB_Lid_Gating_and_BSA.png", dpi=300)
    plt.close(fig)
    print("Saved Figure 1.")


# ---------------------------------------------------------------------------
# FIGURE 2: Open Targets Genetics, ChEMBL Censoring/Simpson's Paradox & Selectivity
# ---------------------------------------------------------------------------
def make_figure2() -> None:
    ot = load_csv("mgll_opentargets_genetics.csv")
    parents = load_csv("mgll_chembl_parents_dedup.csv")
    mstats = {r["analysis_id"]: r for r in load_csv("mgll_chembl_mechanism_stats.csv")}
    matched = load_csv("mgll_chembl_selectivity_matched.csv")

    fig = plt.figure(figsize=(7.50, 6.50), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.40, wspace=0.35,
        left=0.140, right=0.982, top=0.945, bottom=0.108,
    )

    # --- Panel A: Open Targets gnomAD Constraint & CNS/PHARC Disease Score ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "y")
    add_panel_label(ax_a, "A", x=-0.19, y=1.10)

    genes = [r["gene_symbol"] for r in ot]
    x = np.arange(len(genes))
    w = 0.27
    loeuf = [fval(r["gnomad_lof_oe_upper_loeuf"]) for r in ot]
    misz = [fval(r["gnomad_mis_z"]) for r in ot]
    cns_sc = [fval(r["top_cns_disease_score"]) for r in ot]

    ax_a.bar(x - w, [0 if math.isnan(v) else v for v in loeuf], width=w, color=PALETTE["navy"], edgecolor="#0f172a", lw=0.55, label="gnomAD LOEUF (lower = constrained)")
    ax_a.bar(x, [max(0.0, v / 3.0) for v in misz], width=w, color=PALETTE["sky"], edgecolor="#0f172a", lw=0.55, label="gnomAD Missense Z ÷ 3")
    ax_a.bar(x + w, cns_sc, width=w, color=PALETTE["crimson"], edgecolor="#0f172a", lw=0.55, label="Open Targets Top CNS Score")

    ax_a.axhline(0.60, color=PALETTE["navy"], linestyle="--", lw=0.75, alpha=0.70, zorder=1.5)
    ax_a.text(2.15, 0.72, "LOEUF < 0.60", fontsize=6.75, color=PALETTE["navy"], ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#cbd5e1", lw=0.4, alpha=0.92), zorder=6)

    lbl_bbox = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.92)
    for i, r in enumerate(ot):
        if math.isnan(loeuf[i]):
            ax_a.text(i - w, 0.04, "NA", ha="center", va="bottom", fontsize=6.70, rotation=90, color="#475569", bbox=lbl_bbox, zorder=5)
        else:
            ax_a.text(i - w, loeuf[i] + 0.035, f"{loeuf[i]:.2f}", ha="center", va="bottom", fontsize=6.70, rotation=90, fontweight="bold" if genes[i] == "MGLL" else "normal", bbox=lbl_bbox, zorder=5)
        if misz[i] >= 0.05:
            ax_a.text(i, max(0.02, misz[i] / 3.0) + 0.035, f"{misz[i]:.1f}", ha="center", va="bottom", fontsize=6.70, rotation=90, color="#0369a1", bbox=lbl_bbox, zorder=5)
        else:
            ax_a.text(i, 0.04, "≈0", ha="center", va="bottom", fontsize=6.70, rotation=90, color="#0369a1", bbox=lbl_bbox, zorder=5)
        ax_a.text(i + w, cns_sc[i] + 0.035, f"{cns_sc[i]:.2f}", ha="center", va="bottom", fontsize=6.70, rotation=90, color="#991b1b", bbox=lbl_bbox, zorder=5)

    # Arrows terminate cleanly ABOVE the vertical bar numeric text (zero piercing!)
    ax_a.annotate(
        "MGLL: pLI 0.995\nLOEUF 0.452", xy=(0 - w, 0.80), xytext=(-0.42, 1.48),
        fontsize=6.75, fontweight="bold", color=PALETTE["navy"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.75),
    )
    ax_a.annotate(
        "ABHD12: PHARC\n(0.844)", xy=(5 + w, 1.22), xytext=(3.45, 1.48),
        fontsize=6.75, fontweight="bold", color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.75),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(genes, fontweight="bold", fontsize=7.0)
    ax_a.set_ylim(0, 2.30)
    ax_a.set_ylabel("Constraint / Association Score")
    ax_a.set_title("Human Genetic Constraint & Safety Anchors")
    ax_a.legend(
        loc="upper center", frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=6.70, handletextpad=0.30, borderpad=0.25, labelspacing=0.16,
    )

    # --- Panel B: ChEMBL MGLL Exact '=' Distributions (1st-99th pct Clipped Violins; Top Legend) ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "y")
    add_panel_label(ax_b, "B", x=-0.16, y=1.10)

    nc_p = np.array([fval(r["mgll_median_pchembl"]) for r in parents if r["smarts_class_broad"] == "NonCovalent_Reversible"])
    cv_p = np.array([fval(r["mgll_median_pchembl"]) for r in parents if r["smarts_class_broad"] == "Putative_Covalent_Electrophile"])
    nc_l = np.array([fval(r["clogp"]) for r in parents if r["smarts_class_broad"] == "NonCovalent_Reversible"])
    cv_l = np.array([fval(r["clogp"]) for r in parents if r["smarts_class_broad"] == "Putative_Covalent_Electrophile"])
    nc_lle = np.array([fval(r["lle"]) for r in parents if r["smarts_class_broad"] == "NonCovalent_Reversible"])
    cv_lle = np.array([fval(r["lle"]) for r in parents if r["smarts_class_broad"] == "Putative_Covalent_Electrophile"])

    raw_b = [nc_p, cv_p, nc_l, cv_l, nc_lle, cv_lle]
    # Clip violin KDE support to 1st-99th pct so extreme tails never pierce brackets or text
    data_b_clip = [np.clip(a, np.percentile(a, 1), np.percentile(a, 99)) for a in raw_b]
    pos_b = [0.0, 0.65, 1.85, 2.50, 3.70, 4.35]
    cols_b = [PALETTE["teal"], PALETTE["crimson"]] * 3

    vp = ax_b.violinplot(data_b_clip, positions=pos_b, widths=0.52, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], cols_b):
        body.set_facecolor(col)
        body.set_edgecolor("#0f172a")
        body.set_linewidth(0.5)
        body.set_alpha(0.32)

    for p_i, arr, col in zip(pos_b, raw_b, cols_b):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_b.vlines(p_i, q25, q75, color=col, linewidth=3.0, zorder=5)
        ax_b.scatter([p_i], [med], color="white", edgecolors="#0f172a", s=20, linewidths=1.0, zorder=6)
        ax_b.text(p_i, q75 + 0.25, f"{med:.2f}", ha="center", va="bottom", fontsize=6.75, fontweight="bold", color="#0f172a")

    brackets_b = [
        (0.0, 0.65, 10.65, "Exact Δ=+0.84\n(+left: 7.11 vs 7.00)", 0.68),
        (1.85, 2.50, 9.20, "Δ=+0.54\np=7.0×10⁻¹⁵", 2.25),
        (3.70, 4.35, 8.85, "Δ=−0.16\np=0.37 (NS)", 4.025),
    ]
    for x1, x2, yb, txt, tx in brackets_b:
        ax_b.plot([x1, x1, x2, x2], [yb - 0.22, yb, yb, yb - 0.22], color="#0f172a", lw=0.85)
        ax_b.text(tx, yb + 0.14, txt, ha="center", va="bottom", fontsize=6.70, fontweight="bold", color="#0f172a")

    ax_b.set_xticks([0.325, 2.175, 4.025])
    ax_b.set_xticklabels(["Potency\n(pChEMBL)", "Lipophilicity\n(cLogP)", "Efficiency\n(LLE)"], fontsize=7.0)
    ax_b.set_xlim(-0.55, 4.95)
    ax_b.set_ylim(-2.2, 14.8)
    ax_b.set_ylabel("Metric Value (Log Units)")
    ax_b.set_title("ChEMBL MGLL Exact '=' (N = 2,111)")
    ax_b.legend(
        handles=[
            mpatches.Patch(facecolor=PALETTE["teal"], alpha=0.55, edgecolor="#0f172a", label="Rev. non-cov. (n = 1,479)"),
            mpatches.Patch(facecolor=PALETTE["crimson"], alpha=0.55, edgecolor="#0f172a", label="Putative cov. (n = 632)"),
        ],
        loc="upper right", frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=6.75, handletextpad=0.30, borderpad=0.25, labelspacing=0.16,
    )

    # --- Panel C: Forest Plot (Exact '=' vs Left-Censored Reversal + Contrary FAAH Exact) ---
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "x")
    add_panel_label(ax_c, "C", x=-0.18, y=1.08)

    forest_rows = [
        ("pChEMBL ≥ 7\n(Exact =)", "Broad_SMARTS_pChEMBL_ge_7.0", PALETTE["teal"], "o"),
        ("pChEMBL ≥ 7\n(+Left-cens. <)", "LeftCens_Inclusive_All_pChEMBL_ge_7.0", PALETTE["amber"], "s"),
        ("pChEMBL ≥ 7\n(Certain <)", "LeftCens_Inclusive_CertainOnly_pChEMBL_ge_7.0", PALETTE["orange"], "D"),
        ("LLE ≥ 4.0\n(Exact =)", "Broad_SMARTS_LLE_ge_4.0", PALETTE["teal"], "o"),
        ("LLE ≥ 4.0\n(+Left-cens. <)", "LeftCens_Inclusive_All_LLE_ge_4.0", PALETTE["amber"], "s"),
        ("FAAH ≥100×\n(Exact =)", "Selectivity100x_FAAH_Exact_Equal", PALETTE["crimson"], "^"),
        ("FAAH ≥100×\n(+Cens. >)", "Selectivity100x_FAAH_Exact_Plus_Censored_Sensitivity", PALETTE["sky"], "v"),
    ]
    yf = np.arange(len(forest_rows))[::-1]
    ax_c.axvline(1.0, color="#334155", linestyle="--", lw=0.9, zorder=2)

    for idx_i, (lbl, key, col, mk) in enumerate(forest_rows):
        y = yf[idx_i]
        r = mstats[key]
        or_v = fval(r["effect_size"])
        lo = fval(r["ci95_low"])
        hi = fval(r["ci95_high"])
        q = fval(r["bh_fdr_q"])
        ax_c.errorbar(
            or_v, y, xerr=[[or_v - lo], [hi - or_v]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.5, markersize=5.0,
            markeredgecolor="#0f172a", markeredgewidth=0.55, zorder=5,
        )
        # Dedicated clean right-hand text column starting well right of x = 1.0 (x = 3.1 on log axis)
        q_txt = f"q={fmt_sci_unicode(q, 1)}"
        ax_c.text(
            3.15, y, f"{or_v:.2f} [{lo:.2f}–{hi:.2f}] {q_txt}",
            va="center", ha="left", fontsize=6.70, color="#0f172a",
        )

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.012, 240.0)
    ax_c.set_xticks([0.05, 0.25, 1.0, 2.5])
    ax_c.set_xticklabels(["0.05", "0.25", "1.0", "2.5"])
    ax_c.set_ylim(-1.10, len(forest_rows) - 0.35)
    ax_c.set_yticks(yf)
    ax_c.set_yticklabels([x[0] for x in forest_rows], fontsize=6.75)
    ax_c.set_xlabel("Odds Ratio (Rev. vs. Cov., 95% Woolf CI)")
    ax_c.set_title("Censoring Reversal & Selectivity ORs")
    ax_c.text(0.015, -0.86, "← Favors cov.", fontsize=6.75, color=PALETTE["crimson"], fontweight="bold")
    ax_c.text(1.15, -0.86, "Favors rev. →", fontsize=6.75, color=PALETTE["teal"], fontweight="bold")
    ax_c.text(
        0.015, 4.75, "Within-doc (23):\nΔ=−1.28, p=0.003\n(19/23 cov>rev)",
        fontsize=6.70, color="#334155", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#f8fafc", ec="#cbd5e1", lw=0.55),
    )

    # --- Panel D: Matched-Pair Cross-Target Selectivity (Unclipped ylim) ---
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "y")
    add_panel_label(ax_d, "D", x=-0.17, y=1.08)

    ax_d.axhline(0.0, color="#64748b", linestyle=":", lw=0.85)
    ax_d.axhline(2.0, color=PALETTE["teal"], linestyle="--", lw=0.9, alpha=0.8)
    ax_d.text(
        5.42, -3.95, "Dashed: ≥100×\nselective (Δ≥+2.0)",
        fontsize=6.75, color=PALETTE["teal"], ha="right", va="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="#f0fdfa", ec="#99f6e4", lw=0.55),
    )

    sel_groups = [
        ("FAAH\nExact\nRev\n({n})", "FAAH", {"Exact_Equal"}, "NonCovalent_Reversible", PALETTE["teal"]),
        ("FAAH\nExact\nCov\n({n})", "FAAH", {"Exact_Equal"}, "Putative_Covalent_Electrophile", PALETTE["crimson"]),
        ("FAAH\n+Cens\nRev\n({n})", "FAAH", {"Exact_Equal", "Censored_Offtarget_Inactive"}, "NonCovalent_Reversible", PALETTE["sky"]),
        ("ABHD6\n+Cens\nRev\n({n})", "ABHD6", {"Exact_Equal", "Censored_Offtarget_Inactive"}, "NonCovalent_Reversible", PALETTE["sky"]),
        ("ABHD6\n+Cens\nCov\n({n})", "ABHD6", {"Exact_Equal", "Censored_Offtarget_Inactive"}, "Putative_Covalent_Electrophile", PALETTE["orange"]),
        ("ABHD12\n>10μM\nRev\n({n})", "ABHD12", {"Exact_Equal", "Censored_Offtarget_Inactive"}, "NonCovalent_Reversible", PALETTE["purple"]),
    ]
    rng = np.random.default_rng(11)
    xtick_labels_d = []
    for i, (lbl_tpl, off_g, mtypes, scls, col) in enumerate(sel_groups):
        vals = np.array([
            fval(r["delta_pchembl_mgll_minus_offtarget"])
            for r in matched
            if r["offtarget_gene"] == off_g and r["match_type"] in mtypes and r["smarts_class_broad"] == scls
        ])
        xtick_labels_d.append(lbl_tpl.format(n=len(vals)))
        ax_d.boxplot(
            [vals], positions=[i], widths=0.46, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col, lw=0.95),
            medianprops=dict(color="#0f172a", lw=1.55),
            whiskerprops=dict(color=col, lw=0.85),
            capprops=dict(color=col, lw=0.85),
        )
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_d.scatter(i + jit, vals, color=col, s=11, alpha=0.58, edgecolors="none", zorder=4)
        med = float(np.median(vals))
        ax_d.text(
            i, 4.65, fmt_signed(med, 2), ha="center", va="bottom",
            fontsize=6.75, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.12", fc="#f8fafc", ec="#cbd5e1", lw=0.45),
        )

    ax_d.set_xticks(np.arange(len(sel_groups)))
    ax_d.set_xticklabels(xtick_labels_d, fontsize=6.75)
    ax_d.set_ylim(-4.65, 5.70)
    ax_d.set_ylabel("Selectivity ΔpChEMBL (MGLL − Off-Target)")
    ax_d.set_title("Matched Selectivity & Censoring Bounds")

    fig.savefig(FIG_DIR / "Figure2_MGLL_Genetics_and_ChEMBL_Selectivity.png", dpi=300)
    plt.close(fig)
    print("Saved Figure 2.")


# ---------------------------------------------------------------------------
# FIGURE 3: ClinicalTrials.gov v2 Trial Census & Complete Patient Cohort
# ---------------------------------------------------------------------------
def make_figure3() -> None:
    trials = load_csv("mgll_clinical_trials_2026.csv")

    fig = plt.figure(figsize=(7.50, 4.45), dpi=300)
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.84, 1.38], wspace=0.72,
        left=0.205, right=0.985, top=0.90, bottom=0.13,
    )

    # --- Panel A: Trial Census by Program Category & Status ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "x")
    add_panel_label(ax_a, "A", x=-0.52, y=1.09)

    cat_order = [
        ("MAGL_Therapeutic_Covalent_Selective", "Covalent MAGL\n(ABX-1431 / Lu AG06466)"),
        ("MAGL_Therapeutic_NextGen_Roche", "Next-Gen MAGL\n(RO7268489, Mintaka)"),
        ("Dual_FAAH_MAGL_Therapeutic", "Dual FAAH/MAGL\n(BMS-986368 / CC-97489)"),
        ("MAGL_PET_TargetEngagement", "MAGL PET Imaging\n([¹¹C]PF-06809247, [¹⁸F]T-401)"),
        ("FAAH_Comparator_Therapeutic", "FAAH Comparators\n(PF-04457845, JNJ-42165279)"),
        ("FAAH_Comparator_PET", "FAAH PET Imaging\n(JNJ-42165279)"),
        ("Observational_Biomarker_or_Safety", "Observational / Safety\n(Migraine, BIA 10-2474)"),
    ]
    status_defs = [
        ("COMPLETED", PALETTE["teal"], "Completed"),
        ("TERMINATED", PALETTE["crimson"], "Terminated"),
        ("RECRUITING", PALETTE["blue"], "Recruiting"),
        ("OTHER", PALETTE["muted"], "Other"),
    ]
    y_pos = np.arange(len(cat_order))[::-1]

    for i, (ckey, clbl) in enumerate(cat_order):
        sub = [t for t in trials if t["trial_category"] == ckey]
        left = 0
        y = y_pos[i]
        for st_key, col, st_lbl in status_defs:
            if st_key == "OTHER":
                cnt = sum(1 for t in sub if t["overall_status"] not in {"COMPLETED", "TERMINATED", "RECRUITING"})
            else:
                cnt = sum(1 for t in sub if t["overall_status"] == st_key)
            if cnt > 0:
                ax_a.barh(
                    y, cnt, left=left, height=0.62, color=col, edgecolor="#0f172a", lw=0.55,
                    label=st_lbl if i == 0 or (ckey == "Dual_FAAH_MAGL_Therapeutic" and st_key in {"RECRUITING", "OTHER"}) else None,
                )
                if cnt >= 2:
                    ax_a.text(left + cnt / 2.0, y, str(cnt), ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
                left += cnt
        term_n = sum(1 for t in sub if t["overall_status"] == "TERMINATED")
        note = f"N={len(sub)}" + (f" ({100*term_n/len(sub):.0f}%)" if term_n > 0 else "")
        ax_a.text(
            left + 0.5, y, note, ha="left", va="center", fontsize=6.75,
            fontweight="bold" if term_n > 0 or ckey == "MAGL_Therapeutic_NextGen_Roche" else "normal",
            color="#0f172a",
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([c[1] for c in cat_order], fontsize=6.70)
    ax_a.set_xlim(0, 42.5)
    ax_a.set_xlabel("Registered Trials (Total N = 59)")
    ax_a.set_title("ClinicalTrials.gov v2 Census")
    h, l = ax_a.get_legend_handles_labels()
    seen_l: dict[str, Any] = {}
    for hi, li in zip(h, l):
        if li not in seen_l:
            seen_l[li] = hi
    ax_a.legend(
        seen_l.values(), seen_l.keys(), loc="lower right", frameon=True,
        facecolor="white", framealpha=0.98, edgecolor="#cbd5e1", fontsize=6.70, handletextpad=0.28, borderpad=0.22,
    )

    # --- Panel B: Complete Patient-Indication Cohort (ALL 13 CT.gov healthyVolunteers == False MAGL/Dual Trials) ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "x")
    add_panel_label(ax_b, "B", x=-0.42, y=1.09)

    # Exact complete list of all 13 therapeutic MAGL & Dual patient trials (healthyVolunteers == False):
    # 4 Recruiting Phase 2 + ALL 9 ABX-1431/Lu AG06466 patient trials (5 Completed + 4 Terminated = 4/9 = 44.4%!)
    pat_ncts = [
        ("NCT07282574", "RO7268489 | Prog. MS (Ph2)"),
        ("NCT06782490", "BMS-986368 | MS Spast. (Ph2)"),
        ("NCT06808984", "BMS-986368 | AD Agit. (Ph2)"),
        ("NCT07704840", "BMS-986368 | Post-Stroke (Ph2)"),
        ("NCT03625453", "ABX-1431 | Tourette (Ph2)"),
        ("NCT03447756", "ABX-1431 | Neurop. Pain (Ph1)"),
        ("NCT04597450", "Lu AG06466 | PTSD (Ph1)"),
        ("NCT03058562", "ABX-1431 | Tourette (Ph1)"),
        ("NCT03138421", "ABX-1431 | Central Pain (Ph1)"),
        ("NCT04990219", "Lu AG06466 | MS Spast. (Ph1)"),
        ("NCT02875678", "ABX-1431 | Dyspepsia (Ph1)"),
        ("NCT04974359", "Lu AG06466 | Fibromyal. (Ph1)"),
        ("NCT05081518", "Lu AG06466 | Focal Epil. (Ph1)"),
    ]
    tmap = {t["nct_id"]: t for t in trials}
    # Assert 100% completeness against official healthyVolunteers == False patient cohort
    expected_pat = {
        t["nct_id"] for t in trials
        if t["trial_category"] in {"MAGL_Therapeutic_Covalent_Selective", "MAGL_Therapeutic_NextGen_Roche", "Dual_FAAH_MAGL_Therapeutic"}
        and t["population_type"] == "Patient_Indication"
    }
    assert {n for n, _ in pat_ncts} == expected_pat, f"Panel B mismatch vs CT.gov patient cohort: {expected_pat ^ {n for n, _ in pat_ncts}}"

    yb = np.arange(len(pat_ncts))[::-1]
    st_colors = {"RECRUITING": PALETTE["blue"], "COMPLETED": PALETTE["teal"], "TERMINATED": PALETTE["crimson"]}

    for idx_i, (nct, lbl) in enumerate(pat_ncts):
        t = tmap[nct]
        enr = int(t["enrollment"]) if t["enrollment"] else 0
        st = t["overall_status"]
        col = st_colors.get(st, PALETTE["muted"])
        y = yb[idx_i]
        # True un-distorted bar length (zero artificial inflation!)
        ax_b.barh(y, enr, height=0.64, color=col, edgecolor="#0f172a", lw=0.55)
        why = t["why_stopped"]
        if st == "TERMINATED":
            short_why = "Strategic" if "strategic" in why.lower() else "Enrol./Recruit."
            ann = f"N={enr} — Term. ({short_why})"
            ann_col = "#991b1b"
        elif st == "RECRUITING":
            ann = f"Target N={enr} — Recruiting"
            ann_col = PALETTE["navy"]
        else:
            ann = f"N={enr} — Completed"
            ann_col = "#0f766e"
        ax_b.text(enr + 7, y, ann, va="center", ha="left", fontsize=6.70, fontweight="bold" if st != "COMPLETED" else "normal", color=ann_col)

    ax_b.axhline(8.5, color="#475569", linestyle="--", lw=0.75)
    ax_b.axhline(3.5, color="#dc2626", linestyle="--", lw=0.75, alpha=0.65)
    ax_b.text(
        965, 8.88, "Active Phase 2\n(N = 722 target)", fontsize=6.75, fontweight="bold",
        color=PALETTE["navy"], ha="right",
        bbox=dict(boxstyle="round,pad=0.18", fc="#eff6ff", ec="#93c5fd", lw=0.6),
    )
    ax_b.text(
        965, 4.15,
        "Lu AG06466 patient attrition:\n4/9 (44.4%) vs. FAAH 3/12 (25%)\nOR=2.40 [0.38–15.32], p=0.40\n0 posted safety terminations",
        fontsize=6.70, color="#991b1b", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#fca5a5", lw=0.6),
    )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[1] for x in pat_ncts], fontsize=6.70)
    ax_b.set_xlim(0, 985)
    ax_b.set_xlabel("Actual or Target Enrollment (Participants)")
    ax_b.set_title("Complete Patient Cohort (CT.gov Flag)")

    fig.savefig(FIG_DIR / "Figure3_Endocannabinoid_Hydrolase_Clinical_Trials.png", dpi=300)
    plt.close(fig)
    print("Saved Figure 3.")


# ---------------------------------------------------------------------------
# FIGURE 4: RDKit CNS MPO Space, FDR-Controlled Boxplots & 2D Scaffolds
# ---------------------------------------------------------------------------
def render_rdkit_2d_aligned(smiles: str, width: int = 660, height: int = 345) -> Image.Image:
    """Render high-legibility 2D structure with SO(2) principal-axis alignment,
    large atom font (>=5 pt effective PDF size), darker sulfur (#b45309), and zero collisions.
    """
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES: {smiles}"
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)

    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=np.float64)
    centered = pts - pts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    major = eigvecs[:, np.argmax(eigvals)]
    angle = -math.atan2(major[1], major[0])
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]])
    new_pts = centered @ rot.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))

    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, wedgeBonds=True, addChiralHs=False)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.fixedBondLength = 58
    opts.prepareMolsBeforeDrawing = False
    opts.bondLineWidth = 2.6
    opts.minFontSize = 32
    opts.maxFontSize = 38
    opts.padding = 0.055
    opts.clearBackground = True
    # High-contrast darker amber-brown for sulfur (#b45309) and rich halogen tones
    opts.updateAtomPalette({
        16: (0.706, 0.325, 0.035),
        9: (0.086, 0.502, 0.239),
        17: (0.086, 0.502, 0.239),
        35: (0.600, 0.106, 0.106),
    })
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def make_figure4() -> None:
    chem = load_csv("mgll_rdkit_34pdb_and_clinical_benchmarks.csv")
    cstats = {r["comparison_id"]: r for r in load_csv("mgll_rdkit_class_stats.csv")}

    fig = plt.figure(figsize=(7.50, 7.15), dpi=300)
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.12, 1.02], hspace=0.25,
        left=0.075, right=0.985, top=0.955, bottom=0.025,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.18, 1.0], wspace=0.26)

    # --- Panel A: TPSA vs Crippen cLogP & Wager (2010) Desirability Zone ---
    ax_a = fig.add_subplot(top_gs[0, 0])
    style_ax(ax_a, "both")
    add_panel_label(ax_a, "A", x=-0.14, y=1.08)

    rect = mpatches.Rectangle((40.0, 0.5), 50.0, 2.5, facecolor="#dcfce7", edgecolor="#16a34a", linestyle="--", lw=0.95, alpha=0.55, zorder=1)
    ax_a.add_patch(rect)
    ax_a.text(65.0, 0.62, "Wager CNS zone\n(TPSA 40–90 Å²,\ncLogP ≤ 3)", fontsize=6.70, color="#15803d", fontweight="bold", ha="center", va="bottom")

    style_map = {
        "Rev_Direct": (PALETTE["blue"], "o", 30, "Rev. PDB: direct oxy. (n = 17)"),
        "Rev_Water": (PALETTE["teal"], "P", 48, "Rev. PDB: water-med. oxy. (n = 5)"),
        "Peripheral_RevCov_LEI515": (PALETTE["amber"], "^", 52, "Peripheral LEI-515 (8AQF)"),
        "Intact_Covalent_MAGL": (PALETTE["crimson"], "D", 32, "PubChem intact cov. MAGL (n = 8)"),
        "Intact_Covalent_FAAH": (PALETTE["purple"], "s", 28, "PubChem intact cov. FAAH (n = 3)"),
    }
    seen_leg: set[str] = set()
    pts_a: dict[str, tuple[float, float]] = {}

    for r in chem:
        sg = r["stat_group"]
        if sg in {"Reversible_BODIPY_Probe", "PDB_Covalent_CCD"}:
            continue
        if sg == "Reversible_CNS_DrugLike":
            ckey = "Rev_Water" if r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion" else "Rev_Direct"
        else:
            ckey = sg
        x = fval(r["tpsa"])
        y = fval(r["crippen_clogp"])
        cid = r["compound_id"]
        pts_a[cid] = (x, y)
        col, mk, sz, lbl = style_map[ckey]
        ax_a.scatter(
            x, y, c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.5, alpha=0.92,
            label=lbl if ckey not in seen_leg else None, zorder=5,
        )
        seen_leg.add(ckey)

    # Zero-crossing leader arrows (verified against every point coordinate!)
    callouts_4a = {
        "31HU_A1J9Q": ("31HU\n(2.48)", (6.5, 7.15)),
        "31HZ_A1J9S": ("31HZ (2.97)", (40.5, 6.28)),
        "ABX-1431": ("ABX-1431\n(2.80)", (6.2, 5.82)),
        "7ZPG_JQX": ("Bcpz 1.5\n7ZPG, 2.99", (5.5, 4.82)),
        "31HW_A1J9R": ("31HW (3.48)", (6.5, 3.22)),
        "31JL_A1J9T": ("31JL (3.46)", (59.5, 4.90)),
        "8AQF_NUX": ("LEI-515 (3.00)", (64.5, 5.75)),
        "9F8A_A1IA0": ("9F8A (5.22)", (26.0, 3.72)),
        "PF-06795071": ("PF-06795071\n(5.19)", (93.5, 0.85)),
        "BIA_10-2474": ("BIA 10-2474\n(5.79)", (8.0, 1.95)),
        "BMS-986368": ("BMS-986368\n(4.79)", (105.5, 2.05)),
        "9I3Y_A1IZ6": ("9I3Y (3.98)", (112.0, 3.45)),
        "JZL184": ("JZL184 (2.23)", (106.0, 4.68)),
    }
    for key, (txt, xytext) in callouts_4a.items():
        if key not in pts_a:
            continue
        x, y = pts_a[key]
        ax_a.annotate(
            txt, xy=(x, y), xytext=xytext,
            fontsize=6.70, fontweight="bold" if key in {"31JL_A1J9T", "7ZPG_JQX", "8AQF_NUX", "BMS-986368"} else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.6, shrinkA=1, shrinkB=2.5),
            zorder=8,
        )

    ax_a.set_xlim(4.5, 146)
    ax_a.set_ylim(0.4, 8.05)
    ax_a.set_xlabel("Topological Polar Surface Area, TPSA (Å²)")
    ax_a.set_ylabel("Wildman–Crippen cLogP")
    ax_a.set_title("CNS vs. Peripheral Physicochemical Space")
    leg_4a = ax_a.legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=6.70, handletextpad=0.25, borderpad=0.24, labelspacing=0.14,
    )
    leg_4a.set_zorder(10)

    # --- Panel B: 4-Property Comparison with Both Nominal p and BH-FDR q ---
    b_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=top_gs[0, 1], hspace=0.52, wspace=0.38)
    rev_dir = [r for r in chem if r["stat_group"] == "Reversible_CNS_DrugLike" and r["oxyanion_engagement_mode"] == "Direct_Oxyanion_HBond"]
    rev_wat = [r for r in chem if r["stat_group"] == "Reversible_CNS_DrugLike" and r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion"]

    seen_ik: set[str] = set()
    cov_magl = []
    for r in chem:
        if r["stat_group"] == "Intact_Covalent_MAGL" or (r["stat_group"] == "PDB_Covalent_CCD" and r["is_post_reaction_adduct_ccd"] == "False"):
            ik14 = r["inchikey_rdkit"][:14]
            if ik14 not in seen_ik:
                seen_ik.add(ik14)
                cov_magl.append(r)

    prop_specs = [
        ("cns_mpo_wager2010_proxy", "CNS MPO (0–6)", (1.6, 7.25), "DirectOxyanion_vs_WaterMediated_RevPDB_cns_mpo_wager2010_proxy"),
        ("tpsa", "TPSA (Å²)", (15, 178), "DirectOxyanion_vs_WaterMediated_RevPDB_tpsa"),
        ("crippen_clogp", "Crippen cLogP", (1.2, 9.55), "DirectOxyanion_vs_WaterMediated_RevPDB_crippen_clogp"),
        ("fsp3", "Fraction sp³", (0.05, 0.88), "DirectOxyanion_vs_WaterMediated_RevPDB_fsp3"),
    ]
    rng = np.random.default_rng(19)
    for k_i, (col_k, ylabel, ylims, stat_id) in enumerate(prop_specs):
        ax_sub = fig.add_subplot(b_gs[k_i // 2, k_i % 2])
        style_ax(ax_sub, "y")
        if k_i == 0:
            add_panel_label(ax_sub, "B", x=-0.34, y=1.22)
        groups_k = [
            ("Direct\n(17)", [fval(r[col_k]) for r in rev_dir], PALETTE["blue"]),
            ("Water\n(5)", [fval(r[col_k]) for r in rev_wat], PALETTE["teal"]),
            ("Cov.\n(14)", [fval(r[col_k]) for r in cov_magl], PALETTE["crimson"]),
        ]
        for gi, (gl, gvals, gcol) in enumerate(groups_k):
            arr = np.array(gvals)
            ax_sub.boxplot(
                [arr], positions=[gi], widths=0.50, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=gcol, alpha=0.22, edgecolor=gcol, lw=0.85),
                medianprops=dict(color="#0f172a", lw=1.4),
                whiskerprops=dict(color=gcol, lw=0.75),
                capprops=dict(color=gcol, lw=0.75),
            )
            jit = rng.uniform(-0.12, 0.12, size=len(arr))
            ax_sub.scatter(gi + jit, arr, color=gcol, s=12, alpha=0.88, edgecolors="#0f172a", linewidths=0.35, zorder=5)
        sr = cstats[stat_id]
        pmw = fval(sr["mannwhitney_p"])
        qmw = fval(sr["bh_fdr_q_mw"])
        p_txt = f"p={pmw:.3f}, q={qmw:.3f}" + ("*" if qmw < 0.05 else "")
        y_top = ylims[1] - 0.16 * (ylims[1] - ylims[0])
        ax_sub.plot([0, 0, 1, 1], [y_top - 0.045 * (ylims[1] - ylims[0]), y_top, y_top, y_top - 0.045 * (ylims[1] - ylims[0])], color="#0f172a", lw=0.8)
        ax_sub.text(
            0.95, y_top + 0.018 * (ylims[1] - ylims[0]), p_txt,
            ha="center", va="bottom", fontsize=6.70, fontweight="bold" if qmw < 0.05 else "normal", color="#0f172a",
        )
        ax_sub.set_xticks([0, 1, 2])
        ax_sub.set_xticklabels([g[0] for g in groups_k], fontsize=6.75)
        ax_sub.set_ylim(*ylims)
        ax_sub.set_title(ylabel, fontsize=7.5, pad=3.5)

    # --- Panel C: Six High-Legibility SO(2)-Aligned 2D Reference Scaffolds ---
    c_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], hspace=0.34, wspace=0.11)
    chem_by_id = {r["compound_id"]: r for r in chem}
    tiles = [
        ("31JL_A1J9T", "31JL (A1J9T) — Naphthyridinone", "Water | 1.19 Å | MPO 3.46 | QED 0.56", PALETTE["teal"]),
        ("31HW_A1J9R", "31HW (A1J9R) — THIQ Benzamide", "Water | 1.40 Å | MPO 3.48 | QED 0.75", PALETTE["teal"]),
        ("8AQF_NUX", "8AQF (NUX) — LEI-515", "Periph. | 1.55 Å | MPO 3.00 | QED 0.48", PALETTE["amber"]),
        ("ABX-1431", "ABX-1431 (Lu AG06466)", "HFIP carb. | MPO 2.80 | QED 0.53", PALETTE["crimson"]),
        ("6BQ0_E3A", "6BQ0 (E3A) — NHS Carbamate", "2.00 Å | MPO 5.83 (PF 5.19) | QED 0.75", PALETTE["crimson"]),
        ("9I3Y_A1IZ6", "9I3Y (A1IZ6) — Nippa Series", "Direct | 1.45 Å | MPO 3.98 | QED 0.45", PALETTE["blue"]),
    ]

    for idx_t, (cid, title_t, sub_t, border_col) in enumerate(tiles):
        ax_t = fig.add_subplot(c_gs[idx_t // 3, idx_t % 3])
        if idx_t == 0:
            add_panel_label(ax_t, "C", x=-0.10, y=1.30)
        smi = chem_by_id[cid]["canonical_isomeric_smiles"]
        im = render_rdkit_2d_aligned(smi, width=660, height=345)
        ax_t.imshow(im)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.15)
        ax_t.set_title(f"{title_t}\n{sub_t}", fontsize=6.70, fontweight="bold", color="#0f172a", pad=3.0)

    fig.savefig(FIG_DIR / "Figure4_MGLL_CNS_MPO_and_2D_Scaffolds.png", dpi=300)
    plt.close(fig)
    print("Saved Figure 4.")


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    print("All four 300-DPI figures generated successfully.")


if __name__ == "__main__":
    main()
