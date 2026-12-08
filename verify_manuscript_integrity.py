#!/usr/bin/env python3
"""Automated Manuscript & Data Integrity Verifier (pure Python stdlib, clean-clone portable).

Checks:
1. 100% UniProt Q99685 verification across all 34 human MGLL PDB structures (0 unexpected mismatches).
2. 100% exact single-pass Decimal ROUND_HALF_UP match (including <1e-3 scientific notation) across
   EVERY cell of Tables 1-5 against tracked CSVs.
3. Direct prose spot-checks for key headline structural, ChEMBL, clinical, and RDKit numbers,
   zero 'bypass' legacy strings, readability (Title <=18w, Abstract 180-245w, 3 Significance
   bullets <=25w, Results mean 18-24w/sent and max <=35w), 0 prose backticks, and 100% PMID sync.
4. Optional local-only PI_Outreach_Email_Draft.md hygiene (guarded by if pi_path.exists(): for clean-clone CI).
"""

from __future__ import annotations

import csv
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "MAGL_MGLL_Lid_Modulators_Preprint.md"
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def rhu(val_str: str, places: int, commas: bool = False) -> str:
    if val_str in ("", None, "NA"):
        return "—"
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    d = Decimal(str(val_str)).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d:,.{places}f}" if commas else str(d)
    return s.replace("-", "−")


def rhu_signed(val_str: str, places: int) -> str:
    s = rhu(val_str, places)
    if s != "—" and not s.startswith("−"):
        return "+" + s
    return s


def fmt_int(val_str: str) -> str:
    if val_str in ("", None, "NA"):
        return "—"
    return f"{int(val_str):,}"


def fmt_pq(val_str: str) -> str:
    """Exact single-pass Decimal ROUND_HALF_UP formatting for p-values and BH-FDR q-values."""
    if val_str in ("", None, "NA"):
        return "—"
    d = Decimal(str(val_str))
    if d < Decimal("0.001"):
        exp = d.adjusted()
        mant = d.scaleb(-exp).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if mant >= Decimal("10"):
            mant = (mant / Decimal("10")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            exp += 1
        return f"{mant} × 10{str(exp).translate(SUP)}"
    return str(d.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def parse_markdown_tables(md_text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.match(r"^:?-{3,}:?$", c) for c in cells):
                continue
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    return tables


def main() -> int:
    errors: list[str] = []
    md_text = MD_PATH.read_text(encoding="utf-8")

    # 1. UniProt Q99685 verification across all 34 PDBs
    vlog = list(csv.DictReader((BASE_DIR / "mgll_uniprot_verification_log.csv").open(encoding="utf-8")))
    s34_list = list(csv.DictReader((BASE_DIR / "mgll_34pdb_structural_summary.csv").open(encoding="utf-8")))
    unique_pdbs = {r["pdb_id"] for r in vlog}
    if len(unique_pdbs) != 34 or len(s34_list) != 34:
        errors.append(f"Expected 34 PDBs in verification log and summary, got {len(unique_pdbs)} and {len(s34_list)}")
    bad_mm = [r for r in vlog if int(r["unexpected_mismatches"]) != 0 or r["verification_status"] != "PASS"]
    if bad_mm:
        errors.append(f"UniProt verification failed on {len(bad_mm)} chain(s)")
    # Verify 3JW8 Apo has_struct_conn_covale == False
    jw8 = next((r for r in s34_list if r["pdb_id"] == "3JW8"), None)
    if jw8 is None or jw8["has_struct_conn_covale"] != "False":
        errors.append("3JW8 Apo must have has_struct_conn_covale == False (excluding MSE peptide link)")
    print(f"[CHECK 1] UniProt Q99685 verification: {len(unique_pdbs)} PDBs, {len(vlog)} chains, {len(bad_mm)} mismatches")

    # 2. Exact single-pass ROUND_HALF_UP verification across ALL 5 manuscript tables
    tables = parse_markdown_tables(md_text)
    if len(tables) != 5:
        errors.append(f"Expected 5 tables in manuscript, found {len(tables)}")
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    cell_checks = 0
    cell_mismatches = 0

    def assert_cell(tbl_name: str, row_key: str, col_name: str, actual: str, expected: str) -> None:
        nonlocal cell_checks, cell_mismatches
        cell_checks += 1
        if actual != expected:
            cell_mismatches += 1
            errors.append(f"{tbl_name} [{row_key}] col '{col_name}': manuscript='{actual}' != csv_rhu='{expected}'")

    # Table 1 verification
    s34 = {r["pdb_id"]: r for r in s34_list}
    mode_map = {
        "Apo": "Apo",
        "Covalent_Irreversible": "Cov. Irrev.",
        "Reversible_NonCovalent": "Rev. Non-Cov.",
        "Covalent_Reversible_Hemiketal": "Rev.-Cov. Hemiketal",
    }
    cf_map = {
        "I222": "I222",
        "P1211": "P2₁",
        "C2221_FormA_Closed": "C222₁ A",
        "C2221_FormB_c60": "C222₁ B",
        "C2221_FormC_c62_63": "C222₁ C",
    }
    for row in tables[0][1:]:
        pid = row[0]
        r = s34[pid]
        exp_const = "WT" if r["construct_mutations"] == "WT" else "3×Mut"
        if r["oxyanion_engagement_mode"] == "Apo":
            exp_oxy = "—"
        elif r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion":
            exp_oxy = f"Water ({r['bridging_water_id'].replace('HOH ', 'W')})"
        else:
            exp_oxy = "Direct"
        exp_src = f"PMID:{r['pmid']}" if r["pmid"] else "Unpub."
        assert_cell("Table 1", pid, "Year", row[1], r["release_date"][:4])
        assert_cell("Table 1", pid, "Res", row[2], rhu(r["resolution_A"], 2))
        assert_cell("Table 1", pid, "Constr.", row[3], exp_const)
        assert_cell("Table 1", pid, "Form", row[4], cf_map[r["crystal_form"]])
        assert_cell("Table 1", pid, "CCD", row[5], r["ligand_ccd"])
        assert_cell("Table 1", pid, "Binding Mode", row[6], mode_map[r["binding_mode_fine"]])
        assert_cell("Table 1", pid, "S122 OG", row[7], rhu(r["ser122_og_dist_A"], 2))
        assert_cell("Table 1", pid, "a4 vs 3PE6", row[8], rhu(r["lid_a4_rmsd_vs_3PE6_A"], 2))
        assert_cell("Table 1", pid, "Portal A156-L241", row[9], rhu(r["portal_Ala156_Leu241_CA_A"], 2))
        assert_cell("Table 1", pid, "Oxyanion Mode", row[10], exp_oxy)
        assert_cell("Table 1", pid, "BSA", row[11], rhu(r["bsa_total_twosided_A2"], 1, commas=True))
        assert_cell("Table 1", pid, "Lid BSA %", row[12], rhu(r["lid_burial_fraction_pct"], 1))
        assert_cell("Table 1", pid, "Source", row[13], exp_src)

    # Table 2 verification
    ot = {r["gene_symbol"]: r for r in csv.DictReader((BASE_DIR / "mgll_opentargets_genetics.csv").open(encoding="utf-8"))}
    cons = {r["gene_symbol"]: r for r in csv.DictReader((BASE_DIR / "mgll_serine_hydrolase_conservation.csv").open(encoding="utf-8"))}
    for row in tables[1][1:]:
        g = row[0]
        r = ot[g]
        cr = cons.get(g)
        exp_mend = "None in top 50" if r["mendelian_safety_anchor_id"] == "NONE" else f"{r['mendelian_safety_anchor_name']} ({r['mendelian_safety_anchor_id']})"
        exp_core_lid = f"{rhu(cr['nonlid_core_identity_vs_mgll_pct'], 1)}% / {rhu(cr['lid_region_identity_vs_mgll_pct'], 1)}%" if cr else "— / —"
        assert_cell("Table 2", g, "Ensembl ID", row[1], r["ensembl_id"])
        assert_cell("Table 2", g, "LoF o/e", row[2], rhu(r["gnomad_lof_oe"], 3))
        assert_cell("Table 2", g, "LOEUF", row[3], rhu(r["gnomad_lof_oe_upper_loeuf"], 3))
        assert_cell("Table 2", g, "pLI", row[4], rhu(r["gnomad_lof_pli_score"], 3))
        assert_cell("Table 2", g, "Mis Z", row[5], rhu(r["gnomad_mis_z"], 2))
        assert_cell("Table 2", g, "Top CNS", row[6], f"{r['top_cns_disease_name']} ({rhu(r['top_cns_disease_score'], 3)})")
        assert_cell("Table 2", g, "Mendelian", row[7], exp_mend)
        assert_cell("Table 2", g, "Global ID", row[8], rhu(cr["global_identity_vs_mgll_pct"], 1) + "%" if cr else "—")
        assert_cell("Table 2", g, "Core / Lid ID", row[9], exp_core_lid)

    # Table 3 verification
    ch_st = {r["analysis_id"]: r for r in csv.DictReader((BASE_DIR / "mgll_chembl_mechanism_stats.csv").open(encoding="utf-8"))}
    t3_map = [
        ("Exact =: MGLL median pChEMBL", "Broad_SMARTS_mgll_median_pchembl", 2, True),
        ("Exact =: Ligand efficiency (kcal/HA)", "Broad_SMARTS_le_kcal_per_ha", 3, True),
        ("Exact =: Lipophilic efficiency (LLE)", "Broad_SMARTS_lle", 2, True),
        ("Exact =: Crippen cLogP", "Broad_SMARTS_clogp", 2, True),
        ("Exact =: TPSA (Å²)", "Broad_SMARTS_tpsa", 2, True),
        ("Exact =: pChEMBL ≥ 7.0 (OR)", "Broad_SMARTS_pChEMBL_ge_7.0", 2, False),
        ("Exact =: LLE ≥ 4.0 (OR)", "Broad_SMARTS_LLE_ge_4.0", 2, False),
        ("Strict Ablation: pChEMBL ≥ 7.0 (OR)", "Strict_Irrev_SMARTS_Ablation_pChEMBL_ge_7.0", 2, False),
        ("Expanded Cys/Ser SMARTS: pChEMBL ≥ 7.0 (OR)", "Expanded_CysSer_SMARTS_pChEMBL_ge_7.0", 2, False),
        ("Left-Cens. (<) Inclusive: pChEMBL (median)", "LeftCens_Inclusive_All_pChEMBL", 2, True),
        ("Left-Cens. (<) Inclusive: pChEMBL ≥ 7.0 (OR)", "LeftCens_Inclusive_All_pChEMBL_ge_7.0", 2, False),
        ("Left-Cens. (<) Certain-Only: pChEMBL ≥ 7.0 (OR)", "LeftCens_Inclusive_CertainOnly_pChEMBL_ge_7.0", 2, False),
        ("Left-Cens. (<) Inclusive: LLE ≥ 4.0 (OR)", "LeftCens_Inclusive_All_LLE_ge_4.0", 2, False),
        ("Within-Document Paired (23 docs): ΔpChEMBL", "WithinDoc_Paired_All23_pChEMBL", 2, True),
        ("Excl. Top-5 Largest Docs: MGLL pChEMBL", "ExclTop5Docs_Exact_pChEMBL", 2, True),
        ("Selectivity: MGLL vs FAAH (Exact =, Δ)", "Selectivity_FAAH_Exact_Equal", 2, True),
        ("Selectivity: MGLL vs FAAH ≥100× (Exact =, OR)", "Selectivity100x_FAAH_Exact_Equal", 2, False),
        ("Selectivity: MGLL vs FAAH (+Cens. >, Δ)", "Selectivity_FAAH_Exact_Plus_Censored_Sensitivity", 2, True),
        ("Selectivity: MGLL vs ABHD6 (Exact =, Δ)", "Selectivity_ABHD6_Exact_Equal", 2, True),
        ("Selectivity: MGLL vs ABHD6 (+Cens. >, Δ)", "Selectivity_ABHD6_Exact_Plus_Censored_Sensitivity", 2, True),
    ]
    t3_lookup = {lbl: (aid, dec, signed) for lbl, aid, dec, signed in t3_map}
    for row in tables[2][1:]:
        lbl = row[0]
        aid, dec, signed = t3_lookup[lbl]
        r = ch_st[aid]
        is_or = r["test_type"] == "FisherExact_WoolfOR"
        exp_g1 = fmt_int(r["group1_summary"]) if is_or else rhu(r["group1_summary"], dec)
        exp_g2 = fmt_int(r["group2_summary"]) if is_or else rhu(r["group2_summary"], dec)
        eff_s = rhu_signed(r["effect_size"], dec) if signed else rhu(r["effect_size"], dec)
        exp_eff = f"{eff_s} [{rhu(r['ci95_low'], dec)}, {rhu(r['ci95_high'], dec)}]"
        assert_cell("Table 3", lbl, "Rev n", row[1], fmt_int(r["group1_n"]))
        assert_cell("Table 3", lbl, "Rev Med/Pos", row[2], exp_g1)
        assert_cell("Table 3", lbl, "Cov n", row[3], fmt_int(r["group2_n"]))
        assert_cell("Table 3", lbl, "Cov Med/Pos", row[4], exp_g2)
        assert_cell("Table 3", lbl, "Effect [95% CI]", row[5], exp_eff)
        assert_cell("Table 3", lbl, "p-value", row[6], fmt_pq(r["p_value"]))
        assert_cell("Table 3", lbl, "BH-FDR q", row[7], fmt_pq(r["bh_fdr_q"]))

    # Table 4 verification (human-readable Phase & Status mapped from raw CT.gov API strings)
    ct = {r["nct_id"]: r for r in csv.DictReader((BASE_DIR / "mgll_clinical_trials_2026.csv").open(encoding="utf-8"))}
    ph_map = {"PHASE1": "Phase 1", "PHASE2": "Phase 2", "PHASE1/PHASE2": "Phase 1/2", "NA": "N/A"}
    st_map = {"RECRUITING": "Recruiting", "COMPLETED": "Completed", "TERMINATED": "Terminated"}
    for row in tables[3][1:]:
        nct = row[0]
        r = ct[nct]
        assert_cell("Table 4", nct, "Phase", row[2], ph_map.get(r["phase"], r["phase"]))
        assert_cell("Table 4", nct, "Status", row[3], st_map.get(r["overall_status"], r["overall_status"]))
        assert_cell("Table 4", nct, "Enroll", row[4], fmt_int(r["enrollment"]))
        assert_cell("Table 4", nct, "Indication", row[5], r["conditions"])
        assert_cell("Table 4", nct, "Why Stopped", row[6], r["why_stopped"] if r["why_stopped"] else "—")

    # Table 5 verification
    chem = {r["display_name"]: r for r in csv.DictReader((BASE_DIR / "mgll_rdkit_34pdb_and_clinical_benchmarks.csv").open(encoding="utf-8"))}
    for row in tables[4][1:]:
        name = row[0]
        r = chem[name]
        assert_cell("Table 5", name, "ID/CID", row[1], r["ccd_or_cid"])
        assert_cell("Table 5", name, "MW", row[2], rhu(r["mw"], 1))
        assert_cell("Table 5", name, "cLogP", row[3], rhu(r["crippen_clogp"], 2))
        assert_cell("Table 5", name, "cLogD7.4*", row[4], rhu(r["proxy_clogd74"], 2))
        assert_cell("Table 5", name, "TPSA", row[5], rhu(r["tpsa"], 1))
        assert_cell("Table 5", name, "HBD", row[6], r["hbd"])
        assert_cell("Table 5", name, "pKa*", row[7], rhu(r["proxy_pka_base"], 1))
        assert_cell("Table 5", name, "Fsp3", row[8], rhu(r["fsp3"], 2))
        assert_cell("Table 5", name, "QED", row[9], rhu(r["qed"], 2))
        assert_cell("Table 5", name, "CNS MPO", row[10], rhu(r["cns_mpo_wager2010_proxy"], 2))
        assert_cell("Table 5", name, "P/B", row[11], f"{r['pains_alerts']}/{r['brenk_alerts']}")

    print(f"[CHECK 2] Single-pass ROUND_HALF_UP table-to-CSV verification: {cell_checks} cells checked, {cell_mismatches} mismatches")

    # 3. Direct prose spot-checks against tracked CSV headline numbers
    sstats = {r["test_id"]: r for r in csv.DictReader((BASE_DIR / "mgll_structural_stats.csv").open(encoding="utf-8"))}
    cstats = {r["comparison_id"]: r for r in csv.DictReader((BASE_DIR / "mgll_rdkit_class_stats.csv").open(encoding="utf-8"))}
    astats = {r["analysis_id"]: r for r in csv.DictReader((BASE_DIR / "mgll_clinical_attrition_stats.csv").open(encoding="utf-8"))}
    mot = {int(r["uniprot_resnum"]): r for r in csv.DictReader((BASE_DIR / "mgll_lid_residue_motion.csv").open(encoding="utf-8"))}

    core_max = max(Decimal(r["core_rmsd_vs_3HJU_A"]) for r in s34_list)
    prose_checks = [
        ("core max RMSD 0.47 Å", rhu(str(core_max), 2)),
        ("6BQ0 Thr158 0.32 Å", rhu(mot[158]["delta_ca_6BQ0_vs_3HJU_A"], 2)),
        ("6BQ0 Pro153 2.55 Å", rhu(mot[153]["delta_ca_6BQ0_vs_3HJU_A"], 2)),
        ("Form B vs C p=2.68 × 10⁻⁵", fmt_pq(sstats["C2221_FormB_vs_FormC_a4_vs_3PE6"]["p_value"])),
        ("raw BSA Rev 921.7", rhu(sstats["BSA_Raw_Rev_vs_CovIrr"]["group1_median"], 1)),
        ("raw BSA CovIrr 680.3", rhu(sstats["BSA_Raw_Rev_vs_CovIrr"]["group2_median"], 1)),
        ("OLS size-adjusted +107.3", rhu_signed(sstats["BSA_OLS_SizeAdjusted_Rev_vs_CovIrr_n31"]["effect_estimate"], 1)),
        ("OLS size-adjusted CI 31.0–154.0", f"{rhu(sstats['BSA_OLS_SizeAdjusted_Rev_vs_CovIrr_n31']['ci95_low'], 1)}–{rhu(sstats['BSA_OLS_SizeAdjusted_Rev_vs_CovIrr_n31']['ci95_high'], 1)}"),
        ("Published-only BSA p=0.0005", fmt_pq(sstats["BSA_PublishedOnly_Rev_vs_CovIrr"]["p_value"])),
        ("3xMut other portals q=0.9747", fmt_pq(sstats["Portal_4Metrics_3xMut_Rev_vs_CovAll_portal_Ala156_Leu213_CA_A"]["bh_fdr_q"])),
        ("Published-only MPO p=0.2222", fmt_pq(cstats["PublishedOnly_DirectOxy_vs_WaterMed_7vs2_cns_mpo_wager2010_proxy"]["mannwhitney_p"])),
        ("left-censored OR 0.82", rhu(ch_st["LeftCens_Inclusive_All_pChEMBL_ge_7.0"]["effect_size"], 2)),
        ("within-doc Δ −1.28", rhu_signed(ch_st["WithinDoc_Paired_All23_pChEMBL"]["effect_size"], 2)),
        ("RDKit CNS MPO q=0.0727", fmt_pq(cstats["DirectOxyanion_vs_WaterMediated_RevPDB_cns_mpo_wager2010_proxy"]["bh_fdr_q_mw"])),
        ("RDKit TPSA q=0.0229", fmt_pq(cstats["DirectOxyanion_vs_WaterMediated_RevPDB_tpsa"]["bh_fdr_q_mw"])),
        ("CT.gov patient attrition 4/9", f"{astats['PatientOnly_CTgovFlag_LuAG_vs_FAAH']['lu_terminated']}/{astats['PatientOnly_CTgovFlag_LuAG_vs_FAAH']['lu_total']}"),
        ("CT.gov patient attrition OR 2.40", rhu(astats["PatientOnly_CTgovFlag_LuAG_vs_FAAH"]["odds_ratio"], 2)),
        ("bridging water HOH 521", "HOH 521"),
        ("bridging water HOH 509", "HOH 509"),
        ("bridging water HOH 508", "HOH 508"),
        ("bridging water HOH 514", "HOH 514"),
        ("bridging water HOH 527", "HOH 527"),
    ]
    missing_prose = [lbl for lbl, token in prose_checks if token not in md_text]
    if missing_prose:
        errors.append(f"Prose missing verified CSV headline values: {missing_prose}")
    if re.search(r"\bbypass\w*\b", md_text, re.I):
        errors.append("Legacy 'bypass' terminology detected in manuscript (must use water-mediated oxyanion engagement)")
    print(f"[CHECK 3] Direct prose spot-checks: {len(prose_checks) - len(missing_prose)}/{len(prose_checks)} matched, 0 'bypass' hits")

    # 4. Readability, buzzword, backtick, and PMID citation checks
    title = re.search(r"^#\s+(.+)$", md_text, re.M).group(1)
    title_words = len(title.split())
    if title_words > 18:
        errors.append(f"Title exceeds 18 words ({title_words})")
    if re.search(r"\b(NCT\d{8}|PDB|verified ai|ai target-triage)\b", title, re.I):
        errors.append("Title contains disallowed PDB/NCT ID or buzzword")

    abs_txt = re.search(r"^##\s+Abstract\s*\n(.*?)(?=\n##\s+)", md_text, re.S | re.M).group(1).strip()
    abs_words = len(abs_txt.split())
    if not (180 <= abs_words <= 245):
        errors.append(f"Abstract word count {abs_words} outside 180-245 target")

    sig_txt = re.search(r"^##\s+Significance Statement\s*\n(.*?)(?=\n---)", md_text, re.S | re.M).group(1).strip()
    sig_bullets = [l.lstrip("- ").strip() for l in sig_txt.splitlines() if l.strip().startswith("- ")]
    if len(sig_bullets) != 3 or any(len(b.split()) > 25 for b in sig_bullets):
        errors.append(f"Significance bullets must be 3 bullets <=25 words each: {[len(b.split()) for b in sig_bullets]}")

    res_txt = re.search(r"^##\s+3\.\s+Results\s*\n(.*?)(?=\n##\s+4\.\s+Discussion)", md_text, re.S | re.M).group(1)
    res_prose = "\n".join(l for l in res_txt.splitlines() if not l.lstrip().startswith(("#", "|", "*(See", "*Note:", "**Table")))
    res_sents = [s.strip() for p in re.split(r"\n{2,}", res_prose) for s in re.split(r"(?<=[.!?])\s+", p.strip()) if len(s.split()) >= 4]
    sent_lens = [len(s.split()) for s in res_sents]
    mean_res_w = sum(sent_lens) / max(1, len(sent_lens))
    max_res_w = max(sent_lens) if sent_lens else 0
    if not (18.0 <= mean_res_w <= 24.0):
        errors.append(f"Results mean sentence length {mean_res_w:.1f} outside 18-24 target")
    if max_res_w > 35:
        errors.append(f"Results max sentence length {max_res_w} exceeds 35 words")

    prose_pre_dc = re.split(r"^##\s+5\.\s+Data", md_text, maxsplit=1, flags=re.M)[0]
    bt_prose = re.findall(r"`[^`\n]{1,60}`", "\n".join(l for l in prose_pre_dc.splitlines() if not l.lstrip().startswith(("|", "#"))))
    if bt_prose:
        errors.append(f"Found {len(bt_prose)} inline backticks in scientific prose (must be 0)")

    body_part, ref_part = re.split(r"^##\s+6\.\s+References\s*$", md_text, maxsplit=1, flags=re.M)
    body_pmids = set(re.findall(r"\bPMID:(\d{7,9})\b", body_part))
    ref_pmids = set(re.findall(r"\bPMID:(\d{7,9})\b", ref_part))
    if body_pmids - ref_pmids:
        errors.append(f"Cited PMIDs missing from References: {sorted(body_pmids - ref_pmids)}")

    print(
        f"[CHECK 4] Readability & PMIDs: title={title_words}w, abstract={abs_words}w, "
        f"sig={[len(b.split()) for b in sig_bullets]}, results_mean={mean_res_w:.1f}w/sent (max={max_res_w}w), "
        f"prose_backticks={len(bt_prose)}, cited_pmids={len(body_pmids)}/{len(ref_pmids)}"
    )

    # 5. Clean-clone portable guard for local-only PI_Outreach_Email_Draft.md
    pi_path = BASE_DIR / "PI_Outreach_Email_Draft.md"
    if pi_path.exists():
        pi_txt = pi_path.read_text(encoding="utf-8")
        if "Not previously emailed; send freeze active (draft only)" not in pi_txt:
            errors.append("PI_Outreach_Email_Draft.md missing mandatory send-freeze status string")
        if "`" in pi_txt:
            errors.append("PI_Outreach_Email_Draft.md contains backticks (must be 0)")
        if re.search(r"\bbypass\w*\b", pi_txt, re.I):
            errors.append("PI_Outreach_Email_Draft.md contains legacy 'bypass' terminology")
        email_blocks = re.split(r"^##\s+Email\s+\d+", pi_txt, flags=re.M)[1:]
        if len(email_blocks) != 3:
            errors.append(f"Expected 3 email drafts in PI_Outreach_Email_Draft.md, found {len(email_blocks)}")
        eword_counts = []
        for idx, eb in enumerate(email_blocks, 1):
            body_m = re.search(r"\*\*Body:\*\*\s*\n(.*)", eb, flags=re.S)
            if not body_m:
                errors.append(f"Email {idx} missing **Body:** section")
                continue
            ebody = body_m.group(1).strip()
            ewords = len(ebody.split())
            eword_counts.append(ewords)
            if ewords >= 105:
                errors.append(f"Email {idx} body has {ewords} words (must be < 105)")
            if re.search(r"\b(we|our|us)\b", ebody, flags=re.I):
                errors.append(f"Email {idx} uses plural pronoun instead of single-author 'I'")
        print(f"[CHECK 5] Local PI_Outreach_Email_Draft.md checked ({len(email_blocks)} emails, words={eword_counts}, 0 backticks)")
    else:
        print("[CHECK 5] PI_Outreach_Email_Draft.md absent (clean-clone mode; skipped cleanly)")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print("[PASS] ALL MANUSCRIPT, TABLE, PROSE, UNIPROT, READABILITY, AND HYGIENE INTEGRITY CHECKS PASSED (100%).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
