#!/usr/bin/env python3
"""Module 3: Live ClinicalTrials.gov v2 Endocannabinoid Hydrolase Trial Attrition
Audit (Using Official eligibilityModule.healthyVolunteers Flag) & RDKit Wager (2010)
Table 1 CNS MPO Benchmarking Across 34-PDB Human MGLL Ligands and Live-Verified
Clinical/Preclinical Benchmarks.

All ClinicalTrials.gov v2 JSONs, RCSB CCD JSONs, and PubChem PUG-REST responses
are cached in .cache/ for deterministic offline regeneration. All floats are stored
at full unrounded precision via repr().
"""

from __future__ import annotations

import csv
import json
import math
import socket
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import requests
import urllib3.util.connection as urllib3_cn
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, QED, rdMolDescriptors
from scipy import stats

urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
CTGOV_DIR = CACHE_DIR / "ctgov"
CCD_DIR = CACHE_DIR / "ccd"
PUBCHEM_DIR = CACHE_DIR / "pubchem"
for d in (CTGOV_DIR, CCD_DIR, PUBCHEM_DIR):
    d.mkdir(parents=True, exist_ok=True)

CT_QUERIES = [
    "Lu AG06466",
    "ABX-1431",
    "RO7268489",
    "BMS-986368",
    "CC-97489",
    "PF-06809247",
    "T-401",
    "monoacylglycerol lipase",
    "monoglyceride lipase",
    "MAGL",
    "PF-04457845",
    "JNJ-42165279",
    "ASP8477",
    "V158866",
    "SSR411298",
    "BIA 10-2474",
]

# Non-MAGL dietary/mitochondrial/topical false positives returned by generic "MAGL"/"monoacylglycerol" text search
EXCLUDE_NCTS = {
    "NCT01797757",  # Nestle MAG-EPA fish oil
    "NCT02544217",  # Khondrion KH176 mitochondrial disease
    "NCT07690384",  # Rapeseed oil / DAG oil in obesity
    "NCT07366255",  # Topical tripalmitoleoylglycerol in dermatitis
    "NCT06882122",  # Atogepant CGRP observational/migraine
}

# Verified clinical & preclinical intact benchmark compounds queried live from PubChem
PUBCHEM_BENCHMARKS = [
    ("ABX-1431", "ABX-1431 (Lu AG06466)", "Clinical_MAGL_Covalent", "Irreversible_Carbamate", "Abide/Lundbeck clinical lead (Phase 1/2)"),
    ("PF-06795071", "PF-06795071", "Preclinical_MAGL_Covalent", "Irreversible_Carbamate", "Pfizer covalent lead (trifluoromethyl-glycol carbamate)"),
    ("BMS-986368", "BMS-986368 (Irafamdastat)", "Clinical_Dual_FAAH_MAGL_Covalent", "Irreversible_Carbamate", "Celgene/BMS dual FAAH/MAGL (active Phase 2)"),
    ("SAR127303", "SAR127303", "Preclinical_MAGL_Covalent", "Irreversible_Carbamate", "Sanofi covalent lead (intact 4UUQ parent)"),
    ("JZL184", "JZL184", "Tool_MAGL_Covalent", "Irreversible_Carbamate", "Classical covalent 4-nitrophenyl carbamate"),
    ("MJN110", "MJN110", "Tool_MAGL_Covalent", "Irreversible_Carbamate", "Classical covalent NHS carbamate"),
    ("KML29", "KML29", "Tool_MAGL_Covalent", "Irreversible_Carbamate", "Selective covalent HFIP carbamate"),
    ("JJKK-048", "JJKK-048", "Tool_MAGL_Covalent", "Irreversible_TriazoleUrea", "Picomolar covalent triazole urea"),
    ("BIA 10-2474", "BIA 10-2474", "Clinical_FAAH_Covalent", "Irreversible_ImidazoleUrea", "Bial FAAH inhibitor (Phase 1 acute neurotoxicity)"),
    ("PF-04457845", "PF-04457845", "Clinical_FAAH_Covalent", "Irreversible_PyridazineUrea", "Pfizer FAAH clinical comparator"),
    ("JNJ-42165279", "JNJ-42165279", "Clinical_FAAH_Covalent", "Irreversible_Urea", "Janssen FAAH clinical comparator"),
]

# Same 6-rule SMARTS electrophile rules as Module 2
SMARTS_PATTERNS = {
    "carbamate": "[#7]-C(=O)-!@O-[#6,#7]",
    "azole_urea": "[#7]-C(=O)-n1[c,n][c,n][c,n][c,n]1",
    "activated_ester_carbonate": "O=C([#6,#8])-!@O-[c,$(C(F)(F)F),$(C(C(F)(F)F)C(F)(F)F),$(N1C(=O)CCC1=O)]",
    "sulfonyl_phosphonyl_fluoride": "[S,P](=O)F",
    "alpha_keto_electrophile": "[#6]-C(=O)-[$(C(F)(F)),$(c1[n,o,s][c,n][c,n][c,n]1)]",
    "beta_lactam_or_maleimide": "[$(C1(=O)NCC1),$(O=C1C=CC(=O)N1)]",
}
COMPILED_SMARTS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_PATTERNS.items()}

# Transparent SMARTS tiers for 2D basic & acidic pKa* proxy (Wager 2010 Table 1 CNS MPO)
BASIC_PKA_RULES = [
    ("guanidine_amidine", "[NX3;H2,H1][CX3](=[NX2;H1,H0])[NX3]", 11.5),
    ("primary_aliph_amine", "[NX3;H2;!$(NC=O);!$(NS=O);!$(Nc)]", 10.0),
    ("secondary_aliph_amine", "[NX3;H1;!$(NC=O);!$(NS=O);!$(Nc);!$(N-N)]", 9.5),
    ("tertiary_aliph_amine_nonaryl", "[NX3;H0;!$(NC=O);!$(NS=O);!$(Nc);!$(N-N);!$(N~O);!$(N1CCN(c)CC1);!$(N1CCN(C=O)CC1)]", 9.0),
    ("piperazine_attenuated_amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$(Nc);$(N1CCN([c,$(C=O)])CC1)]", 7.5),
    ("imidazole_basic", "c1cnc[nH]1", 7.0),
    ("pyridine_or_azaaryl", "[nX2;r6;H0;!$(n1ccc(=O)cc1);!$(n1ccccc1=O)]", 5.2),
]
ACIDIC_PKA_RULES = [
    ("carboxylic_acid", "[CX3](=O)[OX2H1]", 4.5),
    ("acyl_sulfonamide", "[CX3](=O)[NX3H1][SX4](=O)=O", 5.0),
    ("tetrazole_acid", "c1nnn[nH]1", 4.9),
    ("phenol", "[OX2H1]c1ccccc1", 9.8),
]
BASIC_COMPILED = [(nm, Chem.MolFromSmarts(sm), pka) for nm, sm, pka in BASIC_PKA_RULES]
ACIDIC_COMPILED = [(nm, Chem.MolFromSmarts(sm), pka) for nm, sm, pka in ACIDIC_PKA_RULES]
assert all(pat is not None for _, pat, _ in BASIC_COMPILED), "Invalid BASIC_PKA_RULES SMARTS"
assert all(pat is not None for _, pat, _ in ACIDIC_COMPILED), "Invalid ACIDIC_PKA_RULES SMARTS"
assert all(pat is not None for pat in COMPILED_SMARTS.values()), "Invalid electrophile SMARTS"


def fstr(val: Any) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return ""
    if isinstance(val, (float, np.floating)):
        return repr(float(val))
    return str(val)


def fisher_or_woolf(a: int, b: int, c: int, d: int) -> tuple[float, float, float, float]:
    _, pval = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if min(a, b, c, d) == 0:
        aa += 0.5
        bb += 0.5
        cc += 0.5
        dd += 0.5
    odds_ratio = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(odds_ratio) - 1.959963984540054 * se)
    ci_hi = math.exp(math.log(odds_ratio) + 1.959963984540054 * se)
    return float(odds_ratio), float(ci_lo), float(ci_hi), float(pval)


def fetch_ctgov_trials() -> list[dict[str, Any]]:
    index_cache = CTGOV_DIR / "query_index.json"
    if index_cache.exists():
        nct_ids = json.loads(index_cache.read_text(encoding="utf-8"))
    else:
        found: set[str] = set()
        for q in CT_QUERIES:
            r = requests.get(
                "https://clinicaltrials.gov/api/v2/studies",
                params={"query.term": q, "pageSize": 100},
                timeout=30,
            )
            r.raise_for_status()
            for s in r.json().get("studies", []):
                nct = s.get("protocolSection", {}).get("identificationModule", {}).get("nctId")
                if nct:
                    found.add(nct)
        nct_ids = sorted(found)
        index_cache.write_text(json.dumps(nct_ids, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for nct in nct_ids:
        if nct in EXCLUDE_NCTS:
            continue
        cpath = CTGOV_DIR / f"{nct}.json"
        if cpath.exists():
            data = json.loads(cpath.read_text(encoding="utf-8"))
        else:
            r = requests.get(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=30)
            r.raise_for_status()
            data = r.json()
            cpath.write_text(r.text, encoding="utf-8")

        ps = data.get("protocolSection", {})
        id_m = ps.get("identificationModule", {})
        st_m = ps.get("statusModule", {})
        ds_m = ps.get("designModule", {})
        sp_m = ps.get("sponsorCollaboratorsModule", {})
        iv_m = ps.get("armsInterventionsModule", {})
        cn_m = ps.get("conditionsModule", {})
        desc_m = ps.get("descriptionModule", {})
        el_m = ps.get("eligibilityModule", {})

        title = id_m.get("briefTitle", "")
        official = id_m.get("officialTitle", "")
        summary = desc_m.get("briefSummary", "")
        sponsor = sp_m.get("leadSponsor", {}).get("name", "")
        collaborators = "; ".join(c.get("name", "") for c in sp_m.get("collaborators", []) if c.get("name"))
        stype = ds_m.get("studyType", "")
        phases = "/".join(ds_m.get("phases", [])) if ds_m.get("phases") else "NA"
        status = st_m.get("overallStatus", "")
        why_stopped = (st_m.get("whyStopped") or "").replace("\n", " ").strip()
        enroll = ds_m.get("enrollmentInfo", {}).get("count", "")
        enroll_type = ds_m.get("enrollmentInfo", {}).get("type", "")
        has_results = bool(data.get("hasResults", False))
        conds = "; ".join(cn_m.get("conditions", []))
        ivs_list = [x.get("name", "") for x in iv_m.get("interventions", [])]
        ivs = "; ".join(ivs_list)
        start_dt = st_m.get("startDateStruct", {}).get("date", "")
        comp_dt = st_m.get("primaryCompletionDateStruct", {}).get("date", "")
        hv_flag = el_m.get("healthyVolunteers", None)

        blob = f"{title} {official} {summary} {ivs}".lower()

        if stype == "OBSERVATIONAL" or "bia 10-2474" in blob:
            category = "Observational_Biomarker_or_Safety"
            program = "BIA 10-2474 Inspection" if "bia 10-2474" in blob else "Endocannabinoid Observational"
            target_cls = "FAAH_Safety_Audit" if "bia 10-2474" in blob else "Endocannabinoid_Biomarker"
            mech_cls = "Observational"
        elif "ro7268489" in blob:
            category = "MAGL_Therapeutic_NextGen_Roche"
            program = "RO7268489"
            target_cls = "MAGL_Inhibitor"
            mech_cls = "NextGen_MAGL_Inhibitor"
        elif "pf-06809247" in blob or ("[18f]t-401" in blob) or ("binding" in title.lower() and "lu ag06466" in blob):
            category = "MAGL_PET_TargetEngagement"
            if "pf-06809247" in blob:
                program = "[11C]PF-06809247"
            elif "cc-97489" in blob:
                program = "CC-97489 + [18F]T-401/[11C]MK-3168 PET"
            else:
                program = "Lu AG06466 Brain PET"
            target_cls = "MAGL_PET"
            mech_cls = "PET_Imaging_TargetEngagement"
        elif "lu ag06466" in blob or "abx-1431" in blob:
            category = "MAGL_Therapeutic_Covalent_Selective"
            program = "ABX-1431 / Lu AG06466"
            target_cls = "MAGL_Selective"
            mech_cls = "Irreversible_Covalent_Carbamate"
        elif "bms-986368" in blob or "cc-97489" in blob or "irafamdastat" in blob:
            category = "Dual_FAAH_MAGL_Therapeutic"
            program = "BMS-986368 / CC-97489 (Irafamdastat)"
            target_cls = "Dual_FAAH_MAGL"
            mech_cls = "Irreversible_Covalent_Carbamate"
        elif any(x in blob for x in ("pf-04457845", "jnj-42165279", "asp8477", "v158866", "ssr411298")):
            if "positron emission tomography" in blob and "jnj-42165279" in blob:
                category = "FAAH_Comparator_PET"
            else:
                category = "FAAH_Comparator_Therapeutic"
            program = ""
            for nm in ("PF-04457845", "JNJ-42165279", "ASP8477", "V158866", "SSR411298"):
                if nm.lower() in blob:
                    program = nm
                    break
            target_cls = "FAAH_Selective"
            mech_cls = "Irreversible_Covalent_Urea_Carbamate"
        else:
            continue

        # Primary population classification from official ClinicalTrials.gov eligibilityModule.healthyVolunteers flag
        if hv_flag is True:
            pop_primary = "Healthy_Volunteer"
        elif hv_flag is False:
            pop_primary = "Patient_Indication"
        else:
            pop_primary = "Unspecified"

        # Secondary sensitivity classification by condition/title text heuristic
        is_hv_text = ("healthy" in conds.lower() or "healthy" in title.lower()) and not any(
            k in conds.lower() for k in ("multiple sclerosis", "tourette", "epilepsy", "fibromyalgia", "dyspepsia", "ptsd", "pain", "anxiety", "depress", "cannabis", "spasticity", "alzheimer")
        )
        pop_text_sens = "Healthy_Volunteer" if is_hv_text else "Patient_Indication"

        rows.append({
            "nct_id": nct,
            "trial_category": category,
            "drug_program": program,
            "target_class": target_cls,
            "mechanism_class": mech_cls,
            "study_type": stype,
            "phase": phases,
            "overall_status": status,
            "why_stopped": why_stopped,
            "enrollment": enroll,
            "enrollment_type": enroll_type,
            "has_results": str(has_results),
            "ctgov_healthy_volunteers_flag": "" if hv_flag is None else str(hv_flag),
            "population_type": pop_primary,
            "population_type_text_heuristic": pop_text_sens,
            "lead_sponsor": sponsor,
            "collaborators": collaborators,
            "conditions": conds,
            "interventions": ivs,
            "start_date": start_dt,
            "primary_completion_date": comp_dt,
            "brief_title": title,
        })
    return rows


def fetch_ccd(ccd_id: str) -> dict[str, Any]:
    p = CCD_DIR / f"{ccd_id}.json"
    if not p.exists():
        r = requests.get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_id}", timeout=20)
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def fetch_pubchem_by_name(query_name: str) -> dict[str, Any]:
    safe = query_name.replace(" ", "_").replace("/", "_")
    p = PUBCHEM_DIR / f"{safe}.json"
    if not p.exists():
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{urllib.parse.quote(query_name)}/property/"
            f"IsomericSMILES,CanonicalSMILES,InChIKey,MolecularWeight/JSON"
        )
        r = requests.get(url, timeout=25)
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
    data = json.loads(p.read_text(encoding="utf-8"))
    return data["PropertyTable"]["Properties"][0]


def estimate_pka_clogd74(mol: Chem.Mol, clogp: float) -> tuple[float, float, float, str]:
    """Transparent 2D SMARTS-tier basic/acidic pKa* and smooth Henderson-Hasselbalch cLogD7.4* proxy."""
    max_basic_pka = 0.0
    basic_label = "neutral_nonbasic"
    for nm, pat, pka in BASIC_COMPILED:
        if pat is not None and mol.HasSubstructMatch(pat):
            if pka > max_basic_pka:
                max_basic_pka = pka
                basic_label = nm

    min_acid_pka = 14.0
    for nm, pat, pka in ACIDIC_COMPILED:
        if pat is not None and mol.HasSubstructMatch(pat):
            if pka < min_acid_pka:
                min_acid_pka = pka

    base_corr = math.log10(1.0 + 10.0 ** (max_basic_pka - 7.4)) if max_basic_pka > 0.0 else 0.0
    acid_corr = math.log10(1.0 + 10.0 ** (7.4 - min_acid_pka)) if min_acid_pka < 14.0 else 0.0
    clogd74 = clogp - base_corr - acid_corr
    return max_basic_pka, min_acid_pka, clogd74, basic_label


def wager_2010_cns_mpo(
    clogp: float, clogd74: float, mw: float, tpsa: float, hbd: int, pka_base: float
) -> tuple[float, dict[str, float]]:
    """Exact Wager et al. (2010) Table 1 Pfizer CNS MPO (PMID:22778837, PMID:26991242)."""
    def lin_down(x: float, lo: float, hi: float) -> float:
        if x <= lo:
            return 1.0
        if x >= hi:
            return 0.0
        return (hi - x) / (hi - lo)

    def hump_tpsa(x: float) -> float:
        if x <= 20.0 or x >= 120.0:
            return 0.0
        if 40.0 <= x <= 90.0:
            return 1.0
        if x < 40.0:
            return (x - 20.0) / 20.0
        return (120.0 - x) / 30.0

    comps = {
        "t0_clogp": lin_down(clogp, 3.0, 5.0),
        "t0_clogd": lin_down(clogd74, 2.0, 4.0),
        "t0_mw": lin_down(mw, 360.0, 500.0),
        "t0_tpsa": hump_tpsa(tpsa),
        "t0_hbd": lin_down(float(hbd), 0.5, 3.5),
        "t0_pka": lin_down(pka_base, 8.0, 10.0),
    }
    return float(sum(comps.values())), comps


def build_filter_catalogs() -> tuple[FilterCatalog.FilterCatalog, FilterCatalog.FilterCatalog]:
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p_params), FilterCatalog.FilterCatalog(b_params)


def permutation_median_diff_p(x: np.ndarray, y: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(np.median(x) - np.median(y)))
    comb = np.concatenate([x, y])
    nx = len(x)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(comb)
        if abs(float(np.median(perm[:nx]) - np.median(perm[nx:]))) >= obs - 1e-12:
            count += 1
    return (count + 1.0) / (n_perm + 1.0)


def bootstrap_median_diff_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    obs = float(np.median(x) - np.median(y))
    bx = rng.choice(x, size=(n_boot, len(x)), replace=True)
    by = rng.choice(y, size=(n_boot, len(y)), replace=True)
    diffs = np.median(bx, axis=1) - np.median(by, axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array(pvals, dtype=np.float64)[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(v) for v in out]


def main() -> None:
    # 1. ClinicalTrials.gov v2 Audit
    trial_rows = fetch_ctgov_trials()
    with (BASE_DIR / "mgll_clinical_trials_2026.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trial_rows[0].keys()))
        w.writeheader()
        w.writerows(trial_rows)

    print(f"=== MODULE 3A: CLINICALTRIALS.GOV v2 AUDIT (N={len(trial_rows)} verified trials) ===")
    lu_all = [r for r in trial_rows if r["trial_category"] == "MAGL_Therapeutic_Covalent_Selective"]
    faah_all = [r for r in trial_rows if r["trial_category"] == "FAAH_Comparator_Therapeutic"]
    lu_pat_flag = [r for r in lu_all if r["population_type"] == "Patient_Indication"]
    faah_pat_flag = [r for r in faah_all if r["population_type"] == "Patient_Indication"]
    lu_pat_text = [r for r in lu_all if r["population_type_text_heuristic"] == "Patient_Indication"]
    faah_pat_text = [r for r in faah_all if r["population_type_text_heuristic"] == "Patient_Indication"]

    attr_rows: list[dict[str, Any]] = []
    for aid, lbl, g1, g2 in [
        ("Overall_Therapeutic_LuAG_vs_FAAH", "All therapeutic trials", lu_all, faah_all),
        ("PatientOnly_CTgovFlag_LuAG_vs_FAAH", "Patient-only (CT.gov healthyVolunteers=False)", lu_pat_flag, faah_pat_flag),
        ("PatientOnly_TextHeuristic_LuAG_vs_FAAH", "Patient-only sensitivity (text heuristic)", lu_pat_text, faah_pat_text),
    ]:
        t1 = sum(1 for r in g1 if r["overall_status"] == "TERMINATED")
        t2 = sum(1 for r in g2 if r["overall_status"] == "TERMINATED")
        or_v, lo, hi, p_v = fisher_or_woolf(t1, len(g1) - t1, t2, len(g2) - t2)
        attr_rows.append({
            "analysis_id": aid,
            "description": lbl,
            "lu_terminated": t1,
            "lu_total": len(g1),
            "lu_rate_pct": fstr(100.0 * t1 / max(1, len(g1))),
            "faah_terminated": t2,
            "faah_total": len(g2),
            "faah_rate_pct": fstr(100.0 * t2 / max(1, len(g2))),
            "odds_ratio": fstr(or_v),
            "woolf_ci95_low": fstr(lo),
            "woolf_ci95_high": fstr(hi),
            "fisher_p": fstr(p_v),
        })
        print(
            f"  {lbl:48s}: {t1}/{len(g1)} ({100*t1/len(g1):.1f}%) vs {t2}/{len(g2)} ({100*t2/len(g2):.1f}%) | "
            f"OR={or_v:.2f} [{lo:.2f}, {hi:.2f}], p={p_v:.4f}"
        )

    with (BASE_DIR / "mgll_clinical_attrition_stats.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(attr_rows[0].keys()))
        w.writeheader()
        w.writerows(attr_rows)

    # 2. RDKit Benchmarking across 32 PDB ligands + 11 intact clinical/preclinical benchmarks
    pdb_rows = list(csv.DictReader((BASE_DIR / "mgll_34pdb_structural_summary.csv").open(encoding="utf-8")))
    pains_cat, brenk_cat = build_filter_catalogs()

    chem_rows: list[dict[str, Any]] = []
    smarts_ground_truth: list[tuple[str, str, str, bool]] = []

    for pr in pdb_rows:
        ccd = pr["ligand_ccd"]
        if ccd == "NONE":
            continue
        pid = pr["pdb_id"]
        d = fetch_ccd(ccd)
        desc = d.get("rcsb_chem_comp_descriptor", {})
        smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
        ccd_ik = desc.get("InChIKey") or ""
        smi_parse = smi
        mol = Chem.MolFromSmiles(smi_parse)
        if mol is None and "B1(" in smi_parse:
            smi_parse = smi_parse.replace("B1(", "[B-]1(", 1)
            mol = Chem.MolFromSmiles(smi_parse)
        if mol is None:
            raise RuntimeError(f"RDKit failed to parse CCD {ccd} ({pid}): {smi}")

        rd_ik = Chem.MolToInchiKey(mol)
        ccd_inchi = desc.get("InChI") or ""
        if rd_ik == ccd_ik:
            ik_status = "EXACT_27"
        elif rd_ik[:14] == ccd_ik[:14]:
            ik_status = "CONN_14"
        elif ccd_inchi and Chem.MolToInchi(mol) == ccd_inchi.replace("/q+1", ""):
            ik_status = "ZWITTERION_INCHI_EXACT"
        else:
            ik_status = "MISMATCH"
        assert ik_status in {"EXACT_27", "CONN_14", "ZWITTERION_INCHI_EXACT"}, f"InChIKey mismatch for {pid}:{ccd}: {rd_ik} vs {ccd_ik}"

        is_post_reaction_ccd = (ccd == "64D")
        if pid in {"31HU", "31HW", "31HZ"}:
            medchem_class = "Reversible_Nov2026_DEL_THIQ"
        elif pid == "31JL":
            medchem_class = "Reversible_Nov2026_DEL_Naphthyridinone"
        elif pid == "7ZPG":
            medchem_class = "Reversible_Bcpz1p5_MAGLi432"
        elif pid in {"9I3Y", "9I56", "9I5J", "9I9C"}:
            medchem_class = "Reversible_AI_RocheETH_2025"
        elif pid == "9FY5":
            medchem_class = "Reversible_NanoBRET_Parent_ProbeStudy"
        elif pid in {"8RVF", "9G4M"}:
            medchem_class = "Reversible_Fluorescent_BODIPY_Probe"
        elif pid == "8AQF":
            medchem_class = "Peripherally_Restricted_RevCov_LEI515"
        elif pr["binding_mode_fine"] == "Covalent_Irreversible":
            medchem_class = "PDB_Covalent_Irreversible_CCD"
        else:
            medchem_class = "Reversible_CNS_Other_PDB"

        # Primary drug-like non-fluorophore reversible bucket (includes unconjugated 433.6 Da parent 9FY5;
        # sensitivity analysis below also tests excluding 9FY5 alongside BODIPY probes 8RVF/9G4M)
        if medchem_class in {
            "Reversible_Nov2026_DEL_THIQ",
            "Reversible_Nov2026_DEL_Naphthyridinone",
            "Reversible_Bcpz1p5_MAGLi432",
            "Reversible_AI_RocheETH_2025",
            "Reversible_NanoBRET_Parent_ProbeStudy",
            "Reversible_CNS_Other_PDB",
        }:
            stat_group = "Reversible_CNS_DrugLike"
        elif medchem_class == "Reversible_Fluorescent_BODIPY_Probe":
            stat_group = "Reversible_BODIPY_Probe"
        elif medchem_class == "Peripherally_Restricted_RevCov_LEI515":
            stat_group = "Peripheral_RevCov_LEI515"
        else:
            stat_group = "PDB_Covalent_CCD"

        mw = float(Descriptors.MolWt(mol))
        ha = int(mol.GetNumHeavyAtoms())
        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        qed_val = float(QED.qed(mol))
        pains_n = len(pains_cat.GetMatches(mol))
        brenk_matches = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]
        brenk_n = len(brenk_matches)
        pka_b, pka_a, clogd74, basic_lbl = estimate_pka_clogd74(mol, clogp)
        mpo, comps = wager_2010_cns_mpo(clogp, clogd74, mw, tpsa, hbd, pka_b)
        smarts_hits = [k for k, pat in COMPILED_SMARTS.items() if pat is not None and mol.HasSubstructMatch(pat)]
        smarts_is_cov = len(smarts_hits) > 0

        smarts_ground_truth.append((pid, ccd, pr["binding_mode_broad"], smarts_is_cov))

        display_name = {
            "31HU": "31HU (A1J9Q; THIQ benzamide)",
            "31HW": "31HW (A1J9R; THIQ benzamide)",
            "31HZ": "31HZ (A1J9S; THIQ benzamide)",
            "31JL": "31JL (A1J9T; 2,6-naphthyridin-1-one)",
            "7ZPG": "Bcpz 1.5 / MAGLi 432 (7ZPG/JQX)",
            "8AQF": "LEI-515 (8AQF/NUX)",
            "3PE6": "ZYH (3PE6)",
            "6BQ0": "E3A (6BQ0; intact NHS carbamate)",
            "6AX1": "C0S (6AX1; HFIP carbamate)",
            "3JWE": "SAR629 (3JWE/F4P)",
            "4UUQ": "64D (4UUQ; hydrolyzed adduct)",
            "9F8A": "9F8A (A1IA0)",
            "9FY5": "9FY5 (A1IG3; NanoBRET parent)",
            "9I3Y": "9I3Y (A1IZ6)",
        }.get(pid, f"{pid} ({ccd})")

        chem_rows.append({
            "compound_id": f"{pid}_{ccd}",
            "display_name": display_name,
            "source_type": "RCSB_PDB_CCD",
            "pdb_id": pid,
            "pmid": pr["pmid"],
            "ccd_or_cid": ccd,
            "medchem_class": medchem_class,
            "stat_group": stat_group,
            "oxyanion_engagement_mode": pr["oxyanion_engagement_mode"],
            "is_post_reaction_adduct_ccd": str(is_post_reaction_ccd),
            "coord_binding_mode": pr["binding_mode_fine"],
            "smarts_electrophile_hits": ";".join(smarts_hits) if smarts_hits else "NONE",
            "smarts_predicted_covalent": str(smarts_is_cov),
            "canonical_isomeric_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
            "inchikey_rdkit": rd_ik,
            "inchikey_source": ccd_ik,
            "inchikey_verification": ik_status,
            "mw": fstr(mw),
            "heavy_atoms": ha,
            "crippen_clogp": fstr(clogp),
            "proxy_pka_base": fstr(pka_b),
            "proxy_pka_base_rule": basic_lbl,
            "proxy_clogd74": fstr(clogd74),
            "tpsa": fstr(tpsa),
            "hbd": hbd,
            "hba": hba,
            "rotatable_bonds": rotb,
            "fsp3": fstr(fsp3),
            "qed": fstr(qed_val),
            "pains_alerts": pains_n,
            "brenk_alerts": brenk_n,
            "brenk_alert_names": ";".join(brenk_matches) if brenk_matches else "NONE",
            "cns_mpo_wager2010_proxy": fstr(mpo),
            "mpo_t0_clogp": fstr(comps["t0_clogp"]),
            "mpo_t0_clogd": fstr(comps["t0_clogd"]),
            "mpo_t0_mw": fstr(comps["t0_mw"]),
            "mpo_t0_tpsa": fstr(comps["t0_tpsa"]),
            "mpo_t0_hbd": fstr(comps["t0_hbd"]),
            "mpo_t0_pka": fstr(comps["t0_pka"]),
        })

    # Intact clinical & preclinical PubChem benchmarks
    for qname, disp, mcls, mech_lbl, note in PUBCHEM_BENCHMARKS:
        props = fetch_pubchem_by_name(qname)
        smi = props.get("IsomericSMILES") or props.get("SMILES") or props.get("ConnectivitySMILES") or props.get("CanonicalSMILES") or ""
        pc_ik = props.get("InChIKey", "")
        cid = props.get("CID", "")
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"RDKit failed on PubChem {qname}: {smi}"
        rd_ik = Chem.MolToInchiKey(mol)
        ik_status = "EXACT_27" if rd_ik == pc_ik else ("CONN_14" if rd_ik[:14] == pc_ik[:14] else "MISMATCH")
        assert ik_status in {"EXACT_27", "CONN_14"}, f"PubChem IK mismatch for {qname}: {rd_ik} vs {pc_ik}"

        mw = float(Descriptors.MolWt(mol))
        ha = int(mol.GetNumHeavyAtoms())
        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        qed_val = float(QED.qed(mol))
        pains_n = len(pains_cat.GetMatches(mol))
        brenk_matches = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]
        brenk_n = len(brenk_matches)
        pka_b, pka_a, clogd74, basic_lbl = estimate_pka_clogd74(mol, clogp)
        mpo, comps = wager_2010_cns_mpo(clogp, clogd74, mw, tpsa, hbd, pka_b)
        smarts_hits = [k for k, pat in COMPILED_SMARTS.items() if pat is not None and mol.HasSubstructMatch(pat)]

        sgrp = "Intact_Covalent_FAAH" if "FAAH_Covalent" in mcls and "Dual" not in mcls else "Intact_Covalent_MAGL"
        chem_rows.append({
            "compound_id": qname.replace(" ", "_"),
            "display_name": disp,
            "source_type": "PubChem_Live_Verified",
            "pdb_id": "NONE",
            "pmid": "",
            "ccd_or_cid": f"CID:{cid}",
            "medchem_class": mcls,
            "stat_group": sgrp,
            "oxyanion_engagement_mode": "Clinical_or_Tool_Benchmark",
            "is_post_reaction_adduct_ccd": "False",
            "coord_binding_mode": mech_lbl,
            "smarts_electrophile_hits": ";".join(smarts_hits) if smarts_hits else "NONE",
            "smarts_predicted_covalent": str(len(smarts_hits) > 0),
            "canonical_isomeric_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
            "inchikey_rdkit": rd_ik,
            "inchikey_source": pc_ik,
            "inchikey_verification": ik_status,
            "mw": fstr(mw),
            "heavy_atoms": ha,
            "crippen_clogp": fstr(clogp),
            "proxy_pka_base": fstr(pka_b),
            "proxy_pka_base_rule": basic_lbl,
            "proxy_clogd74": fstr(clogd74),
            "tpsa": fstr(tpsa),
            "hbd": hbd,
            "hba": hba,
            "rotatable_bonds": rotb,
            "fsp3": fstr(fsp3),
            "qed": fstr(qed_val),
            "pains_alerts": pains_n,
            "brenk_alerts": brenk_n,
            "brenk_alert_names": ";".join(brenk_matches) if brenk_matches else "NONE",
            "cns_mpo_wager2010_proxy": fstr(mpo),
            "mpo_t0_clogp": fstr(comps["t0_clogp"]),
            "mpo_t0_clogd": fstr(comps["t0_clogd"]),
            "mpo_t0_mw": fstr(comps["t0_mw"]),
            "mpo_t0_tpsa": fstr(comps["t0_tpsa"]),
            "mpo_t0_hbd": fstr(comps["t0_hbd"]),
            "mpo_t0_pka": fstr(comps["t0_pka"]),
        })

    with (BASE_DIR / "mgll_rdkit_34pdb_and_clinical_benchmarks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chem_rows[0].keys()))
        w.writeheader()
        w.writerows(chem_rows)

    # Validate SMARTS classifier against 32 crystallographic PDB ligands
    tp_raw = sum(1 for _, _, bm, pred in smarts_ground_truth if bm == "Covalent_Ser122" and pred)
    fn_raw = sum(1 for _, _, bm, pred in smarts_ground_truth if bm == "Covalent_Ser122" and not pred)
    fp_raw = sum(1 for _, _, bm, pred in smarts_ground_truth if bm != "Covalent_Ser122" and pred)
    tn_raw = sum(1 for _, _, bm, pred in smarts_ground_truth if bm != "Covalent_Ser122" and not pred)
    print(f"\n=== SMARTS CRYSTALLOGRAPHIC CHECK ON 32 PDB LIGANDS ===")
    print(f"  Raw CCD (incl. hydrolyzed 4UUQ 64D): TP={tp_raw} FN={fn_raw} FP={fp_raw} TN={tn_raw} | Sens={100*tp_raw/(tp_raw+fn_raw):.1f}% Spec={100*tn_raw/(tn_raw+fp_raw):.1f}%")

    # 3. Statistical separation (Direct vs Water-Mediated Oxyanion Engagement & Reversible vs Intact Covalent)
    rev_cns = [r for r in chem_rows if r["stat_group"] == "Reversible_CNS_DrugLike"]
    rev_all = [r for r in chem_rows if r["stat_group"] in {"Reversible_CNS_DrugLike", "Reversible_BODIPY_Probe"}]
    rev_direct = [r for r in rev_cns if r["oxyanion_engagement_mode"] == "Direct_Oxyanion_HBond"]
    rev_water = [r for r in rev_cns if r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion"]
    rev_direct_no9fy5 = [r for r in rev_direct if r["pdb_id"] != "9FY5"]

    cov_seen_ik: set[str] = set()
    cov_intact_magl = []
    for r in chem_rows:
        if r["stat_group"] == "Intact_Covalent_MAGL" or (r["stat_group"] == "PDB_Covalent_CCD" and r["is_post_reaction_adduct_ccd"] == "False"):
            ik14 = r["inchikey_rdkit"][:14]
            if ik14 not in cov_seen_ik:
                cov_seen_ik.add(ik14)
                cov_intact_magl.append(r)

    class_stat_rows: list[dict[str, Any]] = []
    metrics = ["mw", "crippen_clogp", "proxy_clogd74", "tpsa", "fsp3", "qed", "cns_mpo_wager2010_proxy", "brenk_alerts"]

    def add_comp_block(fdr_fam: str, comp_name: str, g1: list[dict[str, Any]], g1_lbl: str, g2: list[dict[str, Any]], g2_lbl: str) -> None:
        for m in metrics:
            v1 = np.array([float(r[m]) for r in g1], dtype=np.float64)
            v2 = np.array([float(r[m]) for r in g2], dtype=np.float64)
            _, p_mw = stats.mannwhitneyu(v1, v2, alternative="two-sided")
            p_perm = permutation_median_diff_p(v1, v2, n_perm=10000, seed=42)
            diff_obs, ci_lo, ci_hi = bootstrap_median_diff_ci(v1, v2, n_boot=5000, seed=42)
            class_stat_rows.append({
                "comparison_id": f"{comp_name}_{m}",
                "fdr_family": fdr_fam,
                "analysis_set": comp_name,
                "metric": m,
                "group1_label": g1_lbl,
                "group1_n": len(v1),
                "group1_median": fstr(float(np.median(v1))),
                "group1_iqr": f"{float(np.percentile(v1,25)):.6f};{float(np.percentile(v1,75)):.6f}",
                "group2_label": g2_lbl,
                "group2_n": len(v2),
                "group2_median": fstr(float(np.median(v2))),
                "group2_iqr": f"{float(np.percentile(v2,25)):.6f};{float(np.percentile(v2,75)):.6f}",
                "median_diff_g1_minus_g2": fstr(diff_obs),
                "boot_ci95_low": fstr(ci_lo),
                "boot_ci95_high": fstr(ci_hi),
                "mannwhitney_p": fstr(float(p_mw)),
                "perm10k_p": fstr(float(p_perm)),
                "bh_fdr_q_mw": "",
            })

    # Primary 24-test family (consistent BH-FDR across the 3 primary comparisons x 8 descriptors)
    add_comp_block("Primary_24", "Primary_RevCNS_vs_IntactCovMAGL", rev_cns, "Reversible_CNS_PDB", cov_intact_magl, "Intact_Covalent_MAGL")
    add_comp_block("Primary_24", "DirectOxyanion_vs_WaterMediated_RevPDB", rev_direct, "RevPDB_Direct_Oxyanion", rev_water, "RevPDB_WaterMediated_Oxyanion")
    add_comp_block("Primary_24", "Sensitivity_AllRevPDB_vs_IntactCovMAGL", rev_all, "All_Reversible_PDB", cov_intact_magl, "Intact_Covalent_MAGL")

    # Sensitivity family: (a) excluding NanoBRET parent 9FY5 (n=16 vs 5), and (b) paper-level aggregation (8 vs 2 papers)
    add_comp_block("Sensitivity_Probe_Paper", "Sensitivity_DirectOxy_vs_WaterMed_Excl9FY5", rev_direct_no9fy5, "RevPDB_Direct_Excl9FY5", rev_water, "RevPDB_WaterMediated_Oxyanion")

    # Study/deposition-group medians (8 vs 2 incl. unpublished 9Q8D) + published-paper-only sensitivity (7 vs 2)
    by_paper_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_paper_wat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pub_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pub_wat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rev_direct:
        by_paper_dir[r["pmid"] or r["pdb_id"]].append(r)
        if r["pmid"]:
            by_pub_dir[r["pmid"]].append(r)
    for r in rev_water:
        by_paper_wat[r["pmid"] or r["pdb_id"]].append(r)
        if r["pmid"]:
            by_pub_wat[r["pmid"]].append(r)

    paper_dir_recs = [{m: float(np.median([float(x[m]) for x in grp])) for m in metrics} for grp in by_paper_dir.values()]
    paper_wat_recs = [{m: float(np.median([float(x[m]) for x in grp])) for m in metrics} for grp in by_paper_wat.values()]
    add_comp_block("Sensitivity_Probe_Paper", "PaperLevel_DirectOxy_vs_WaterMed_8vs2", paper_dir_recs, "DirectOxy_StudyGroups", paper_wat_recs, "WaterMed_StudyGroups")

    pub_dir_recs = [{m: float(np.median([float(x[m]) for x in grp])) for m in metrics} for grp in by_pub_dir.values()]
    pub_wat_recs = [{m: float(np.median([float(x[m]) for x in grp])) for m in metrics} for grp in by_pub_wat.values()]
    add_comp_block("Sensitivity_PublishedOnly", "PublishedOnly_DirectOxy_vs_WaterMed_7vs2", pub_dir_recs, "DirectOxy_PublishedPapers", pub_wat_recs, "WaterMed_PublishedPapers")

    for fam in ("Primary_24", "Sensitivity_Probe_Paper", "Sensitivity_PublishedOnly"):
        frows = [r for r in class_stat_rows if r["fdr_family"] == fam]
        q_mw = bh_fdr([float(r["mannwhitney_p"]) for r in frows])
        for r, q in zip(frows, q_mw):
            r["bh_fdr_q_mw"] = fstr(q)

    with (BASE_DIR / "mgll_rdkit_class_stats.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(class_stat_rows[0].keys()))
        w.writeheader()
        w.writerows(class_stat_rows)

    print(f"\n=== MODULE 3B: RDKIT CNS MPO BENCHMARKING (N={len(chem_rows)} verified records) ===")
    for aset in ("DirectOxyanion_vs_WaterMediated_RevPDB", "Sensitivity_DirectOxy_vs_WaterMed_Excl9FY5", "PaperLevel_DirectOxy_vs_WaterMed_8vs2"):
        print(f"\n  [{aset}]")
        for r in class_stat_rows:
            if r["analysis_set"] == aset and r["metric"] in {"cns_mpo_wager2010_proxy", "tpsa", "crippen_clogp", "fsp3"}:
                print(
                    f"    {r['metric']:24s} | G1({r['group1_n']:2d})={float(r['group1_median']):6.2f} vs "
                    f"G2({r['group2_n']:2d})={float(r['group2_median']):6.2f} | diff={float(r['median_diff_g1_minus_g2']):+6.2f} "
                    f"[{float(r['boot_ci95_low']):+.2f},{float(r['boot_ci95_high']):+.2f}] | p_MW={float(r['mannwhitney_p']):.4g} p_perm={float(r['perm10k_p']):.4g} q={float(r['bh_fdr_q_mw']):.4g}"
                )


if __name__ == "__main__":
    main()
