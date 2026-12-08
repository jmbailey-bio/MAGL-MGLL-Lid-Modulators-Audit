#!/usr/bin/env python3
"""Compile MAGL_MGLL_Lid_Modulators_Preprint.md into a typeset 300-DPI academic
preprint PDF with uniform full-width figures (~7.41 in, zero max-height shrinkage),
CSS pagination hygiene (orphans/widows, hyphens: none, white-space: nowrap), and
verified PDF metadata (/Author, /Title).
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "MAGL_MGLL_Lid_Modulators_Preprint.md"
PDF_PATH = BASE_DIR / "MAGL_MGLL_Lid_Modulators_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

MANUSCRIPT_TITLE = (
    "Lid-Domain Conformational Gating, Serine Hydrolase Selectivity, "
    "and Clinical Trial Attrition Across Human Monoacylglycerol Lipase Inhibitors"
)
AUTHOR_NAME = "Jacob M. Bailey"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/Figure1_MGLL_34PDB_Lid_Gating_and_BSA.png": (
        "Figure 1. Human MGLL (Q99685) 34-Structure Lid-Domain Gating, C222₁ Crystal-Form Stratification, and Size-Adjusted Shrake–Rupley BSA. "
        "(A) Lid helix α4 (Thr157–Ala177) Cα RMSD after 195-residue α/β-hydrolase core superposition against open apo 3HJU and closed 3PE6, "
        "highlighting C222₁ Crystal Form B (c = 60.2–60.5 Å, n = 6, α4 vs. 3PE6 median 5.95 Å: 7ZPG, 8AQF, 8PTQ, 8PTR, 31HU, 31JL) versus "
        "Form C (c = 62.2–63.0 Å, n = 16, median 3.63 Å incl. 31HW, 31HZ; p = 2.68 × 10⁻⁵; within-form rev. vs. cov. non-significant). "
        "(B) Per-residue backbone ΔCα across canonical Q99685 (1–303) confirming a rigid core (0.00–0.47 Å) and lid-localized plasticity "
        "(Thr158: 12.69 Å in 3PE6, 6.01 Å in 8AQF, 5.48 Å in 31JL; open covalent 6BQ0 moves 0.32 Å at Thr158 with lid peak 2.55 Å at Pro153). "
        "(C) Stacked α/β-core BSA and operational lid-domain ablation ΔBSA (Pro129–Gly210) with ±1 SD rigid-body jitter (0.50 Å, n = 20) and "
        "small-fragment cryoprotectant baselines (3HJU glycerol 304.8 Å²; 31JL ethylene glycol 247.0 Å²). "
        "(D) Two-sided BSA across binding mechanisms with explicit pooling bracket spanning water-mediated (n = 5) and direct oxyanion-engaging (n = 19) "
        "reversible complexes (pooled median 921.7 vs. 680.3 Å² for irreversible adducts; raw +241.4 Å², p = 3.04 × 10⁻⁶; OLS size-adjusted +107.3 Å², "
        "p = 0.0003; BSA/HA 31.1 vs. 29.1 Å²/HA, p = 0.60, reflecting cleaved leaving groups in 5/7 irreversible crystal adducts)."
    ),
    "figures/Figure2_MGLL_Genetics_and_ChEMBL_Selectivity.png": (
        "Figure 2. Human Endocannabinoid Genetic Constraint (Open Targets v4), ChEMBL Left-Censoring Reversal, and Serine Hydrolase Selectivity. "
        "(A) gnomAD LOEUF, scaled missense Z-score (Z ÷ 3), and top CNS disease score across six endocannabinoid pathway genes, showing strict "
        "MGLL loss-of-function intolerance (LOEUF = 0.452, pLI = 0.995), CNR1 missense constraint (Z = 3.37), and autosomal recessive ABHD12 PHARC "
        "neurodegeneration (MONDO_0012984, score 0.844). "
        "(B) Distributions of pChEMBL, Crippen cLogP, and LLE across 2,111 exact-equality human MGLL ChEMBL parents (1,479 reversible vs. 632 putative "
        "covalent; violin tails clipped at 1st–99th percentiles for visual clarity), annotated with the left-censored-inclusive median shift (7.11 vs. 7.00). "
        "(C) Odds-ratio forest plot (95% Woolf CI, BH-FDR q) demonstrating reversal of the exact-record potency advantage (OR = 2.06) at censoring bounds after adding 479 "
        "left-censored (< X nM, 98.7% covalent) parents (OR = 0.82; certain-only OR = 0.72), LLE ≥ 4.0 shift to unity at censoring bounds (OR = 1.00), within-document "
        "Simpson's paradox (19/23 paired studies covalent > reversible, median Δ = −1.28, p = 0.0026), and exact versus censored-inclusive FAAH ≥ 100× selectivity. "
        "(D) Matched-pair cross-target selectivity (ΔpChEMBL, unclipped y-range) against FAAH, ABHD6, and ABHD12 (n = 12 reversible parents only, "
        "all right-censored > 10 μM coded at pChEMBL 5.0; zero covalent ABHD12 comparators)."
    ),
    "figures/Figure3_Endocannabinoid_Hydrolase_Clinical_Trials.png": (
        "Figure 3. Live ClinicalTrials.gov v2 Census (N = 59 Verified Studies) and Complete Patient-Indication MAGL Cohort. "
        "(A) Registered study counts stratified by program category and overall status across selective covalent MAGL (ABX-1431/Lu AG06466, N = 15), "
        "next-generation MAGL inhibitor RO7268489 (Mintaka, N = 1), dual FAAH/MAGL inhibitor BMS-986368/CC-97489 (N = 9), MAGL PET imaging (N = 4), "
        "FAAH therapeutic comparators (N = 24), FAAH PET (N = 1), and observational/safety studies (N = 5). "
        "(B) Complete cohort of all 13 patient-indication MAGL and dual-hydrolase trials defined by the official ClinicalTrials.gov healthyVolunteers = False "
        "registry flag (true un-inflated enrollment bars): four recruiting Phase 2 studies (N = 722 combined target) alongside all nine ABX-1431/Lu AG06466 "
        "patient trials (five completed including NCT03138421 central pain, four terminated = 44.4% vs. FAAH 3/12 = 25.0%, Fisher OR = 2.40, 95% CI 0.38–15.32, "
        "p = 0.40, statistically indistinguishable; zero posted safety or CB1-related terminations)."
    ),
    "figures/Figure4_MGLL_CNS_MPO_and_2D_Scaffolds.png": (
        "Figure 4. RDKit Wager (2010) Table 1 CNS MPO Benchmarking, FDR-Controlled Property Distributions, and SO(2)-Aligned 2D Scaffolds. "
        "(A) TPSA versus Crippen cLogP comparing direct oxyanion-engaging reversible PDB ligands (n = 17, incl. unconjugated NanoBRET parent 9FY5), "
        "water-mediated oxyanion-engaging reversible crystals (n = 5: Bcpz 1.5/7ZPG and 31HU–31JL), peripherally restricted direct-engaging hemiketal "
        "LEI-515 (8AQF), intact PubChem covalent MAGL leads (n = 8), and intact FAAH comparators (n = 3) against the Wager full-desirability box "
        "(TPSA 40–90 Å², cLogP ≤ 3.0; PF-06795071 sits inside, whereas BMS-986368 at TPSA 98.0 Å² sits outside). "
        "(B) Four-property comparison across direct oxyanion (n = 17), water-mediated oxyanion (n = 5), and deduplicated intact covalent MAGL inhibitors "
        "(n = 14: 8 PubChem leads plus 6 non-hydrolyzed PDB covalent CCDs), displaying both nominal Mann–Whitney p and BH-FDR q (only TPSA clears FDR at q = 0.023*; "
        "CNS MPO q = 0.073, study-group p = 0.18, published-only p = 0.22). "
        "(C) High-legibility SO(2)-aligned 2D structures of six reference ligands—31JL (2,6-naphthyridin-1-one), 31HW (THIQ benzamide), peripheral LEI-515 (8AQF), "
        "clinical carbamate ABX-1431, intact NHS carbamate E3A (6BQ0 CCD; PF-06795071 MPO 5.19), and Nippa et al. direct-engaging series entry 9I3Y (RCSB hit compound 17; "
        "listed as compound 29 in article data table)—with MPO and QED."
    ),
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    """Replace figure placeholders with full-width figures, using publication-standard
    float placement so large figures never strand half-empty pages above them."""
    # Remove markdown placeholders first and record where Figure 1 sits directly
    p1 = r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>Figure1_MGLL_34PDB_Lid_Gating_and_BSA\.png</a>\.\)</em></p>"
    p2 = r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>Figure2_MGLL_Genetics_and_ChEMBL_Selectivity\.png</a>\.\)</em></p>"
    p3 = r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>Figure3_Endocannabinoid_Hydrolase_Clinical_Trials\.png</a>\.\)</em></p>"
    p4 = r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>Figure4_MGLL_CNS_MPO_and_2D_Scaffolds\.png</a>\.\)</em></p>"

    f1 = make_figure_html("figures/Figure1_MGLL_34PDB_Lid_Gating_and_BSA.png")
    f2 = make_figure_html("figures/Figure2_MGLL_Genetics_and_ChEMBL_Selectivity.png")
    f3 = make_figure_html("figures/Figure3_Endocannabinoid_Hydrolase_Clinical_Trials.png")
    f4 = make_figure_html("figures/Figure4_MGLL_CNS_MPO_and_2D_Scaffolds.png")

    html, n1 = re.subn(p1, f1, html)
    html, n2 = re.subn(p2, "", html)
    html, n3 = re.subn(p3, "", html)
    html, n4 = re.subn(p4, "", html)
    assert (n1, n2, n3, n4) == (1, 1, 1, 1), f"Placeholder match mismatch: {(n1, n2, n3, n4)}"

    # Float Figure 2 right after Table 4's footnote so Page 6 packs Table 3b + §3.2 sel + §3.3 + Table 4 cleanly
    anchor_f2 = r"(all 9 ABX-1431/Lu AG06466 patient trials shown in Figure 3B\)\.</em></p>)"
    html, m2 = re.subn(anchor_f2, r"\1\n" + f2, html, count=1)
    assert m2 == 1, f"Failed to anchor Figure 2 float (m2={m2})"

    # Float Figure 3 right after §3.4 paragraph 2 so Page 7 packs Figure 2 + §3.4 intro & FDR stats cleanly
    anchor_f3 = r"(did not separate significantly \(4\.66 versus 3\.10, .*?</p>)"
    html, m3 = re.subn(anchor_f3, r"\1\n" + f3, html, count=1)
    assert m3 == 1, f"Failed to anchor Figure 3 float (m3={m3})"

    # Float Figure 4 right after Table 5's footnote so Page 8 packs Figure 3 + §3.4 benchmarks + Table 5 cleanly
    anchor_f4 = r"(20-heavy-atom acyl adduct after Ser122 reaction\)\.</em></p>)"
    html, m4 = re.subn(anchor_f4, r"\1\n" + f4, html, count=1)
    assert m4 == 1, f"Failed to anchor Figure 4 float (m4={m4})"

    return html


def postprocess_html(html: str) -> str:
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"<p><em>Note:", r'<p class="table-footnote"><em>Note:', html)
    html = re.sub(r"(<h2>6\. References</h2>\s*)<ol>", r'\1<ol class="ref-list">', html, count=1)

    # Render radiotracer isotopes cleanly in HTML tables without altering markdown CSV match strings
    html = html.replace("[11C]", "[<sup>11</sup>C]").replace("[18F]", "[<sup>18</sup>F]")

    idx = [0]

    def repl_tbl(_: re.Match[str]) -> str:
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    nowrap_patterns = [
        r"(\b(?:p|q|OR|LOEUF|pLI|Δ|N|n)(?:\s*[=≤≥<]\s*)[+−\-]?\d+(?:,\d+)*(?:\.\d+)?(?:\s*×\s*10[⁻−][⁰¹²³⁴⁵⁶⁷⁸⁹]+)?)",
        r"(\[[+−\-]?\d+(?:\.\d+)?,\s*[+−\-]?\d+(?:\.\d+)?\]|\d+(?:\.\d+)?–\d+(?:\.\d+)?\s*Å²?)",
        r"(\d+(?:\.\d+)?\s*×\s*10[⁻−][⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        r"(\b(?:NCT\d{8}|PMID:\d{7,9}|ENSG\d{11}|MONDO_\d{7}|OMIM:\d{6})\b)",
    ]

    def _apply_outside_tags(src: str, pattern: str) -> str:
        parts = re.split(r"(<[^>]+>)", src)
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(pattern, r'<span class="nw">\1</span>', parts[i])
        return "".join(parts)

    for pat in nowrap_patterns:
        html = _apply_outside_tags(html, pat)

    return html


CSS = """
@page {
  size: letter;
  margin: 0.44in 0.48in 0.48in 0.48in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 7.9pt;
  line-height: 1.31;
  color: #111827;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 12.2pt;
  line-height: 1.24;
  color: #0f172a;
  margin: 0 0 5.0pt 0;
  padding-bottom: 4.5pt;
  border-bottom: 1.6pt solid #1d4ed8;
}
h2 {
  font-size: 10.1pt;
  color: #0f172a;
  margin: 8.5pt 0 3.8pt 0;
  padding-bottom: 1.8pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 9.0pt;
  color: #1e3a8a;
  margin: 6.8pt 0 2.6pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  margin: 0 0 3.2pt 0;
  text-align: justify;
  hyphens: none;
  orphans: 2;
  widows: 2;
}
p.meta-block {
  text-align: left;
  hyphens: none;
  line-height: 1.30;
  font-size: 7.75pt;
  margin-bottom: 3.8pt;
}
p.meta-block a { white-space: nowrap; }
p.table-title {
  margin: 5.0pt 0 2.0pt 0;
  break-after: avoid;
  page-break-after: avoid;
  text-align: left;
  hyphens: none;
  font-size: 7.85pt;
}
p.table-footnote {
  font-size: 6.65pt;
  line-height: 1.22;
  color: #334155;
  text-align: left;
  hyphens: none;
  margin: -2.8pt 0 4.8pt 0;
  break-before: avoid;
  page-break-before: avoid;
}
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 4.2pt 0; }
ul, ol { margin: 2.0pt 0 4.0pt 0; padding-left: 14.5pt; }
li { margin-bottom: 1.8pt; text-align: left; hyphens: none; orphans: 2; widows: 2; }
ol.ref-list { font-size: 6.75pt; line-height: 1.18; }
ol.ref-list li { margin-bottom: 1.05pt; }
span.nw { white-space: nowrap; }
sub, sup { font-size: 72%; line-height: 0; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 7.0pt;
  background: #f1f5f9;
  padding: 0.2pt 1.4pt;
  border-radius: 1.8pt;
  color: #0f172a;
  overflow-wrap: anywhere;
  hyphens: none;
}
code.nowrap { white-space: nowrap; }
a { color: #1d4ed8; text-decoration: none; }

table.tbl {
  width: 100%;
  border-collapse: collapse;
  margin: 2.6pt 0 4.8pt 0;
  font-size: 6.1pt;
  line-height: 1.18;
  table-layout: fixed;
}
table.tbl thead { display: table-header-group; }
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  text-align: left;
  padding: 2.3pt 2.1pt;
  border-top: 1.1pt solid #334155;
  border-bottom: 0.85pt solid #475569;
  vertical-align: bottom;
  overflow-wrap: break-word;
  hyphens: none;
}
table.tbl td {
  padding: 1.9pt 2.1pt;
  border-bottom: 0.5pt solid #cbd5e1;
  vertical-align: top;
  overflow-wrap: break-word;
  hyphens: none;
}
table.tbl tr { break-inside: avoid; page-break-inside: avoid; }
table.tbl tbody tr:nth-child(even) { background: #f8fafc; }

/* Table 1: 14 cols (23 representative PDBs covering all 18 papers + 9Q8D) */
table.tbl-1 { font-size: 5.65pt; }
table.tbl-1 td { padding: 2.35pt 2.1pt; }
table.tbl-1 th:nth-child(1) { width: 4.5%; }
table.tbl-1 th:nth-child(2) { width: 4.3%; text-align: center; }
table.tbl-1 th:nth-child(3) { width: 4.5%; text-align: center; }
table.tbl-1 th:nth-child(4) { width: 5.5%; }
table.tbl-1 th:nth-child(5) { width: 6.4%; }
table.tbl-1 th:nth-child(6) { width: 5.6%; text-align: center; }
table.tbl-1 th:nth-child(7) { width: 12.6%; }
table.tbl-1 th:nth-child(8) { width: 5.8%; text-align: center; }
table.tbl-1 th:nth-child(9) { width: 6.5%; text-align: center; }
table.tbl-1 th:nth-child(10) { width: 7.5%; text-align: center; }
table.tbl-1 th:nth-child(11) { width: 9.8%; }
table.tbl-1 th:nth-child(12) { width: 6.8%; text-align: center; }
table.tbl-1 th:nth-child(13) { width: 5.8%; text-align: center; }
table.tbl-1 th:nth-child(14) { width: 14.4%; }

/* Table 2: 10 cols (Open Targets + Core/Lid Conservation) */
table.tbl-2 { font-size: 5.95pt; break-inside: avoid; page-break-inside: avoid; }
table.tbl-2 th:nth-child(1) { width: 6.4%; }
table.tbl-2 th:nth-child(2) { width: 12.8%; }
table.tbl-2 th:nth-child(3) { width: 5.8%; text-align: center; }
table.tbl-2 th:nth-child(4) { width: 5.8%; text-align: center; }
table.tbl-2 th:nth-child(5) { width: 5.4%; text-align: center; }
table.tbl-2 th:nth-child(6) { width: 5.5%; text-align: center; }
table.tbl-2 th:nth-child(7) { width: 20.5%; }
table.tbl-2 th:nth-child(8) { width: 18.8%; }
table.tbl-2 th:nth-child(9) { width: 6.8%; text-align: center; }
table.tbl-2 th:nth-child(10) { width: 12.2%; text-align: center; }

/* Table 3: 8 cols (ChEMBL stats + bias audits) */
table.tbl-3 { font-size: 5.85pt; line-height: 1.14; }
table.tbl-3 td { padding: 1.55pt 2.0pt; }
table.tbl-3 th:nth-child(1) { width: 32.5%; }
table.tbl-3 th:nth-child(2) { width: 5.8%; text-align: center; }
table.tbl-3 th:nth-child(3) { width: 8.2%; text-align: center; }
table.tbl-3 th:nth-child(4) { width: 5.8%; text-align: center; }
table.tbl-3 th:nth-child(5) { width: 8.2%; text-align: center; }
table.tbl-3 th:nth-child(6) { width: 19.5%; text-align: center; }
table.tbl-3 th:nth-child(7) { width: 10.0%; text-align: center; }
table.tbl-3 th:nth-child(8) { width: 10.0%; text-align: center; }

/* Table 4: 7 cols (Clinical trials) */
table.tbl-4 { font-size: 5.8pt; line-height: 1.13; break-inside: avoid; page-break-inside: avoid; }
table.tbl-4 td { padding: 1.35pt 2.0pt; }
table.tbl-4 th { padding: 1.9pt 2.0pt; }
table.tbl-4 th:nth-child(1) { width: 10.8%; }
table.tbl-4 th:nth-child(2) { width: 20.5%; }
table.tbl-4 th:nth-child(3) { width: 7.2%; text-align: center; }
table.tbl-4 th:nth-child(4) { width: 9.2%; }
table.tbl-4 th:nth-child(5) { width: 5.8%; text-align: center; }
table.tbl-4 th:nth-child(6) { width: 23.5%; }
table.tbl-4 th:nth-child(7) { width: 23.0%; }

/* Table 5: 12 cols (RDKit CNS MPO) */
table.tbl-5 { font-size: 5.65pt; line-height: 1.12; break-inside: avoid; page-break-inside: avoid; }
table.tbl-5 td { padding: 1.3pt 1.9pt; }
table.tbl-5 th { padding: 1.8pt 1.9pt; }
table.tbl-5 th:nth-child(1) { width: 23.5%; }
table.tbl-5 th:nth-child(2) { width: 11.2%; }
table.tbl-5 th:nth-child(3) { width: 6.4%; text-align: center; }
table.tbl-5 th:nth-child(4) { width: 5.8%; text-align: center; }
table.tbl-5 th:nth-child(5) { width: 7.2%; text-align: center; }
table.tbl-5 th:nth-child(6) { width: 6.8%; text-align: center; }
table.tbl-5 th:nth-child(7) { width: 4.5%; text-align: center; }
table.tbl-5 th:nth-child(8) { width: 5.4%; text-align: center; }
table.tbl-5 th:nth-child(9) { width: 5.6%; text-align: center; }
table.tbl-5 th:nth-child(10) { width: 5.6%; text-align: center; }
table.tbl-5 th:nth-child(11) { width: 8.2%; text-align: center; }
table.tbl-5 th:nth-child(12) { width: 9.8%; text-align: center; }

/* Uniform full-width publication figure cards (~7.41 in width, ZERO max-height shrinkage!) */
figure.pub-fig {
  margin: 3.2pt 0 4.2pt 0;
  padding: 3.0pt 4.5pt;
  border: 0.6pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure.pub-fig img {
  width: 100%;
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto 2.6pt auto;
}
figure.pub-fig figcaption {
  font-size: 6.6pt;
  line-height: 1.19;
  color: #334155;
  text-align: left;
  hyphens: none;
}
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError("Neither WeasyPrint native libs nor Google Chrome / Chromium found.")


def stamp_pdf_metadata(pdf_path: Path) -> int:
    doc = pymupdf.open(str(pdf_path))
    doc.set_metadata({
        "title": MANUSCRIPT_TITLE,
        "author": AUTHOR_NAME,
        "subject": "Human Monoacylglycerol Lipase (MGLL) Structural, Genetic, Cheminformatics, and Clinical Study",
        "keywords": "MGLL, MAGL, lid domain, water-mediated oxyanion engagement, serine hydrolase, ABHD12, PHARC, CNS MPO, clinical trials",
    })
    tmp_out = pdf_path.with_suffix(".stamped.pdf")
    doc.save(str(tmp_out), deflate=True)
    n_pages = len(doc)
    doc.close()
    tmp_out.replace(pdf_path)
    return n_pages


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = postprocess_html(body)
    body = inject_figures(body)
    html_doc = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />'
        f'<meta name="author" content="{AUTHOR_NAME}" />'
        f"<title>{MANUSCRIPT_TITLE}</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    TMP_HTML.write_text(html_doc, encoding="utf-8")

    compiled_via = "weasyprint"
    try:
        import weasyprint  # type: ignore
        weasyprint.HTML(string=html_doc, base_url=str(BASE_DIR)).write_pdf(str(PDF_PATH))
    except Exception:
        compiled_via = "chrome-headless"
        cmd = [
            find_chrome(),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            TMP_HTML.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not PDF_PATH.exists():
            print(res.stdout, res.stderr, file=sys.stderr)
            sys.exit(1)

    n_pages = stamp_pdf_metadata(PDF_PATH)
    print(f"Compiled PDF via {compiled_via}: {PDF_PATH.name} ({PDF_PATH.stat().st_size // 1024} KB, {n_pages} pages)")


if __name__ == "__main__":
    main()
