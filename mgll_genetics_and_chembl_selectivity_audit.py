#!/usr/bin/env python3
"""Module 2: Open Targets v4 Human Endocannabinoid Genetics & Live ChEMBL Serine
Hydrolase Selectivity Matrix (MGLL vs. FAAH, ABHD6, ABHD12), Including Left-Censoring
(<X nM), Document-Clustered Bootstrap, Within-Document Paired Simpson's Paradox,
and Expanded Electrophile SMARTS Sensitivity Analyses.

All Open Targets GraphQL responses and paginated ChEMBL REST responses are cached
in .cache/ so every CSV regenerates deterministically offline. All numeric CSV
fields store full unrounded floating-point precision via repr().
"""

from __future__ import annotations

import csv
import json
import math
import socket
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import requests
import urllib3.util.connection as urllib3_cn
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from scipy import stats

urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
OT_CACHE = CACHE_DIR / "opentargets"
CHEMBL_CACHE = CACHE_DIR / "chembl"
for d in (OT_CACHE, CHEMBL_CACHE):
    d.mkdir(parents=True, exist_ok=True)

OT_ENDPOINT = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"

OT_GENES = [
    ("MGLL", "ENSG00000074416"),
    ("CNR1", "ENSG00000118432"),
    ("CNR2", "ENSG00000188822"),
    ("FAAH", "ENSG00000117480"),
    ("ABHD6", "ENSG00000163686"),
    ("ABHD12", "ENSG00000100997"),
]

# Verified human single-protein ChEMBL target IDs (resolved by UniProt accession)
CHEMBL_TARGETS = {
    "MGLL": ("CHEMBL4191", "Q99685"),
    "FAAH": ("CHEMBL2243", "O00519"),
    "ABHD6": ("CHEMBL2189127", "Q9BV23"),
    "ABHD12": ("CHEMBL5516", "Q8N2K0"),
}

# Primary 6-rule SMARTS panel for serine-hydrolase covalent electrophiles:
# - carbamate: acyclic N-C(=O)-O-[C,N] (excludes cyclic oxazolidinones via !@)
# - azole_urea: N-C(=O)-azole (triazole/imidazole/tetrazole ureas)
# - activated_ester_carbonate: acyclic ester/carbonate with aryl, CF3, HFIP, or NHS leaving group
# - sulfonyl_phosphonyl_fluoride: aliphatic or aromatic [S,P](=O)F fluorides
# - alpha_keto_electrophile: carbon-linked CF2/CF3 ketones (e.g., alpha,alpha-difluoroketones) & alpha-ketoheterocycles
# - beta_lactam_or_maleimide: 4-membered beta-lactams and maleimides
SMARTS_PATTERNS = {
    "carbamate": "[#7]-C(=O)-!@O-[#6,#7]",
    "azole_urea": "[#7]-C(=O)-n1[c,n][c,n][c,n][c,n]1",
    "activated_ester_carbonate": "O=C([#6,#8])-!@O-[c,$(C(F)(F)F),$(C(C(F)(F)F)C(F)(F)F),$(N1C(=O)CCC1=O)]",
    "sulfonyl_phosphonyl_fluoride": "[S,P](=O)F",
    "alpha_keto_electrophile": "[#6]-C(=O)-[$(C(F)(F)),$(c1[n,o,s][c,n][c,n][c,n]1)]",
    "beta_lactam_or_maleimide": "[$(C1(=O)NCC1),$(O=C1C=CC(=O)N1)]",
}
STRICT_IRREV_KEYS = {
    "carbamate",
    "azole_urea",
    "activated_ester_carbonate",
    "sulfonyl_phosphonyl_fluoride",
    "beta_lactam_or_maleimide",
}

# Expanded sensitivity SMARTS capturing additional Cys/Ser electrophiles (disulfides, epoxides/aziridines,
# Michael acceptors, alpha-halo carbonyls, acyl nitriles/cyanamides, isocyanates/isothiocyanates,
# aryl sulfonyl esters/halides) plus optional NH-aryl urea edge cases (e.g., PF-04457845/JNJ-42165279 class)
EXPANDED_CYS_SER_SMARTS = {
    "disulfide": "[SX2]-[SX2]",
    "epoxide_aziridine": "[O,N]1CC1",
    "michael_acceptor": "[CX3]=[CX3]-[CX3]=O",
    "alpha_halo_carbonyl": "[F,Cl,Br,I]-[CX4]-C(=O)",
    "acyl_nitrile_cyanamide": "[#7,O]-C#N",
    "isothiocyanate_isocyanate": "[#7]=C=[O,S]",
    "aryl_sulfonyl_halide_or_ester": "c-S(=O)(=O)-[O,Cl,F]",
}
NH_ARYL_UREA_SMARTS = "[NX3;H1]-C(=O)-[NX3;H1]-c"

COMPILED_SMARTS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_PATTERNS.items()}
COMPILED_EXP_CYS_SER = {k: Chem.MolFromSmarts(v) for k, v in EXPANDED_CYS_SER_SMARTS.items()}
COMPILED_NH_ARYL_UREA = Chem.MolFromSmarts(NH_ARYL_UREA_SMARTS)
assert all(v is not None for v in COMPILED_SMARTS.values())
assert all(v is not None for v in COMPILED_EXP_CYS_SER.values())
assert COMPILED_NH_ARYL_UREA is not None

CNS_TA_IDS = {"MONDO_0005071", "MONDO_0002025"}  # nervous system disorder, psychiatric disorder


def fstr(val: Any) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return ""
    if isinstance(val, (float, np.floating)):
        return repr(float(val))
    return str(val)


def fetch_opentargets_genes() -> list[dict[str, Any]]:
    cache_file = OT_CACHE / "opentargets_6genes.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        query = """
        query TargetGenetics($ensemblId: String!) {
          target(ensemblId: $ensemblId) {
            id
            approvedSymbol
            approvedName
            geneticConstraint {
              constraintType
              exp
              obs
              oe
              oeLower
              oeUpper
              score
              upperBin
              upperBin6
            }
            associatedDiseases(page: {index: 0, size: 50}) {
              count
              rows {
                score
                disease {
                  id
                  name
                  therapeuticAreas {
                    id
                    name
                  }
                }
                datatypeScores {
                  id
                  score
                }
              }
            }
            safetyLiabilities {
              event
              eventId
              datasource
            }
          }
        }
        """
        raw = {}
        for sym, ens in OT_GENES:
            r = requests.post(
                OT_ENDPOINT,
                json={"query": query, "variables": {"ensemblId": ens}},
                timeout=30,
            )
            r.raise_for_status()
            payload = r.json()
            if "errors" in payload:
                raise RuntimeError(f"Open Targets GraphQL error for {sym}: {payload['errors']}")
            raw[sym] = payload["data"]["target"]
        cache_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    # Direct disease lookup for PHARC syndrome (MONDO_0012984) in Open Targets Platform v4
    pharc_cache = OT_CACHE / "opentargets_pharc_MONDO_0012984.json"
    if pharc_cache.exists():
        pharc_direct_data = json.loads(pharc_cache.read_text(encoding="utf-8"))
    else:
        pharc_query = """
        query DiseaseAnchor($efoId: String!) {
          disease(efoId: $efoId) {
            id
            name
            associatedTargets(page: {index: 0, size: 50}) {
              count
              rows {
                score
                target {
                  id
                  approvedSymbol
                }
              }
            }
          }
        }
        """
        r_pharc = requests.post(
            OT_ENDPOINT,
            json={"query": pharc_query, "variables": {"efoId": "MONDO_0012984"}},
            timeout=30,
        )
        r_pharc.raise_for_status()
        pharc_payload = r_pharc.json()
        if "errors" in pharc_payload:
            raise RuntimeError(f"Open Targets GraphQL error for MONDO_0012984: {pharc_payload['errors']}")
        pharc_direct_data = pharc_payload["data"]["disease"]
        pharc_cache.write_text(json.dumps(pharc_direct_data, indent=2), encoding="utf-8")

    pharc_direct_by_target: dict[str, dict[str, Any]] = {
        row["target"]["id"]: {
            "disease": {"id": pharc_direct_data["id"], "name": pharc_direct_data["name"]},
            "score": row["score"],
        }
        for row in pharc_direct_data.get("associatedTargets", {}).get("rows", [])
    }

    rows: list[dict[str, Any]] = []
    for sym, ens in OT_GENES:
        t = raw[sym]
        cons = {c["constraintType"]: c for c in t.get("geneticConstraint", [])}
        lof = cons.get("lof", {})
        mis = cons.get("mis", {})
        syn = cons.get("syn", {})

        ad = t.get("associatedDiseases", {})
        drows = ad.get("rows", [])
        top_any = drows[0] if drows else None

        cns_rows = [
            d for d in drows
            if any(ta["id"] in CNS_TA_IDS for ta in d["disease"].get("therapeuticAreas", []))
        ]
        top_cns = cns_rows[0] if cns_rows else None

        # Explicit Mendelian / genetic_literature anchor using direct MONDO_0012984 lookup first
        mendelian_rows = [
            d for d in drows
            if any(ds["id"] == "genetic_literature" and ds["score"] >= 0.3 for ds in d.get("datatypeScores", []))
        ]
        pharc_row = pharc_direct_by_target.get(ens) or next((d for d in drows if d["disease"]["id"] == "MONDO_0012984"), None)
        mend_anchor = pharc_row or (mendelian_rows[0] if mendelian_rows else None)

        gen_assoc_cns = [
            d for d in cns_rows
            if any(ds["id"] in {"genetic_association", "genetic_literature"} for ds in d.get("datatypeScores", []))
        ]

        rows.append({
            "gene_symbol": t["approvedSymbol"],
            "ensembl_id": t["id"],
            "approved_name": t["approvedName"],
            "gnomad_lof_obs": lof.get("obs", ""),
            "gnomad_lof_exp": fstr(lof.get("exp")),
            "gnomad_lof_oe": fstr(lof.get("oe")),
            "gnomad_lof_oe_lower": fstr(lof.get("oeLower")),
            "gnomad_lof_oe_upper_loeuf": fstr(lof.get("oeUpper")),
            "gnomad_lof_pli_score": fstr(lof.get("score")),
            "gnomad_lof_upper_bin6": lof.get("upperBin6", ""),
            "gnomad_mis_obs": mis.get("obs", ""),
            "gnomad_mis_exp": fstr(mis.get("exp")),
            "gnomad_mis_oe": fstr(mis.get("oe")),
            "gnomad_mis_z": fstr(mis.get("score")),
            "gnomad_syn_oe": fstr(syn.get("oe")),
            "total_associated_diseases": ad.get("count", 0),
            "top_disease_id": top_any["disease"]["id"] if top_any else "",
            "top_disease_name": top_any["disease"]["name"] if top_any else "",
            "top_disease_score": fstr(top_any["score"]) if top_any else "",
            "top_cns_disease_id": top_cns["disease"]["id"] if top_cns else "",
            "top_cns_disease_name": top_cns["disease"]["name"] if top_cns else "",
            "top_cns_disease_score": fstr(top_cns["score"]) if top_cns else "",
            "n_cns_diseases_top50": len(cns_rows),
            "n_genetic_cns_diseases_top50": len(gen_assoc_cns),
            "mendelian_safety_anchor_id": mend_anchor["disease"]["id"] if mend_anchor else "NONE",
            "mendelian_safety_anchor_name": mend_anchor["disease"]["name"] if mend_anchor else "None in top 50",
            "mendelian_safety_anchor_score": fstr(mend_anchor["score"]) if mend_anchor else "",
            "n_safety_liabilities": len(t.get("safetyLiabilities", [])),
        })
    return rows


def fetch_chembl_activities(target_sym: str, target_id: str) -> list[dict[str, Any]]:
    cache_file = CHEMBL_CACHE / f"{target_sym}_{target_id}_ic50_ki.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    activities: list[dict[str, Any]] = []
    offset = 0
    limit = 1000
    while True:
        params = {
            "target_chembl_id": target_id,
            "standard_type__in": "IC50,Ki",
            "limit": limit,
            "offset": offset,
        }
        r = requests.get(f"{CHEMBL_BASE}/activity.json", params=params, timeout=45)
        r.raise_for_status()
        data = r.json()
        batch = data.get("activities", [])
        for a in batch:
            activities.append({
                "molecule_chembl_id": a.get("molecule_chembl_id"),
                "parent_molecule_chembl_id": a.get("parent_molecule_chembl_id") or a.get("molecule_chembl_id"),
                "canonical_smiles": a.get("canonical_smiles"),
                "standard_type": a.get("standard_type"),
                "standard_relation": a.get("standard_relation"),
                "standard_value": a.get("standard_value"),
                "standard_units": a.get("standard_units"),
                "pchembl_value": a.get("pchembl_value"),
                "assay_chembl_id": a.get("assay_chembl_id"),
                "assay_type": a.get("assay_type"),
                "document_chembl_id": a.get("document_chembl_id"),
                "data_validity_comment": a.get("data_validity_comment"),
            })
        if not data.get("page_meta", {}).get("next"):
            break
        offset += limit

    cache_file.write_text(json.dumps(activities), encoding="utf-8")
    return activities


def strip_salt_largest_frag(smiles: str) -> Chem.Mol | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def classify_smarts(mol: Chem.Mol) -> tuple[str, str, list[str], bool, bool]:
    hits = [name for name, pat in COMPILED_SMARTS.items() if pat is not None and mol.HasSubstructMatch(pat)]
    extra_cys_ser = any(pat is not None and mol.HasSubstructMatch(pat) for pat in COMPILED_EXP_CYS_SER.values())
    nh_aryl_urea = bool(COMPILED_NH_ARYL_UREA is not None and mol.HasSubstructMatch(COMPILED_NH_ARYL_UREA))

    if not hits:
        broad = "NonCovalent_Reversible"
        strict = "NonCovalent_Reversible"
    else:
        strict_hits = [h for h in hits if h in STRICT_IRREV_KEYS]
        broad = "Putative_Covalent_Electrophile"
        strict = "Putative_Covalent_Strict" if strict_hits else "NonCovalent_Reversible"

    expanded_cys_ser = bool(hits) or extra_cys_ser
    expanded_plus_urea = expanded_cys_ser or nh_aryl_urea
    return broad, strict, hits, expanded_cys_ser, expanded_plus_urea


def aggregate_target_compounds(activities: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Deduplicate by parent_molecule_chembl_id using median exact pChEMBL ('='),
    while explicitly retaining left-censored potent ('<'/'<=' in nM) and right-censored
    inactive ('>'/'>=' in nM) bounds plus primary document provenance.
    """
    exact_vals: dict[str, list[float]] = defaultdict(list)
    left_bounds: dict[str, list[float]] = defaultdict(list)
    right_bounds: dict[str, list[float]] = defaultdict(list)
    smiles_map: dict[str, str] = {}
    assays_map: dict[str, set[str]] = defaultdict(set)
    exact_docs: dict[str, list[str]] = defaultdict(list)
    left_docs: dict[str, list[str]] = defaultdict(list)

    for a in activities:
        if a.get("data_validity_comment") is not None:
            continue
        pid = a.get("parent_molecule_chembl_id") or a.get("molecule_chembl_id")
        if not pid:
            continue
        smi = a.get("canonical_smiles")
        if smi and pid not in smiles_map:
            smiles_map[pid] = smi
        if a.get("assay_chembl_id"):
            assays_map[pid].add(a["assay_chembl_id"])

        rel = (a.get("standard_relation") or "").strip()
        pchembl = a.get("pchembl_value")
        doc = a.get("document_chembl_id") or "UNKNOWN"
        units = a.get("standard_units") or ""
        sval = a.get("standard_value")

        if rel == "=" and pchembl is not None:
            try:
                exact_vals[pid].append(float(pchembl))
                exact_docs[pid].append(doc)
            except ValueError:
                pass
        elif rel in {"<", "<="} and sval is not None and units == "nM":
            try:
                val_nm = float(sval)
                if val_nm > 0:
                    left_bounds[pid].append(-math.log10(val_nm * 1e-9))
                    left_docs[pid].append(doc)
            except ValueError:
                pass
        elif rel in {">", ">="} and sval is not None and units == "nM":
            try:
                val_nm = float(sval)
                if val_nm > 0:
                    right_bounds[pid].append(-math.log10(val_nm * 1e-9))
            except ValueError:
                pass

    out: dict[str, dict[str, Any]] = {}
    all_ids = set(exact_vals.keys()) | set(left_bounds.keys()) | set(right_bounds.keys())
    for pid in sorted(all_ids):
        ev = exact_vals.get(pid, [])
        lb = left_bounds.get(pid, [])
        rb = right_bounds.get(pid, [])
        dlist = exact_docs.get(pid) or left_docs.get(pid) or []
        prim_doc = Counter(dlist).most_common(1)[0][0] if dlist else ""
        out[pid] = {
            "parent_chembl_id": pid,
            "smiles": smiles_map.get(pid, ""),
            "primary_document_id": prim_doc,
            "n_exact": len(ev),
            "median_pchembl": float(np.median(ev)) if ev else None,
            "min_pchembl": float(np.min(ev)) if ev else None,
            "max_pchembl": float(np.max(ev)) if ev else None,
            "n_left_lt": len(lb),
            "median_left_lower_pchembl": float(np.median(lb)) if lb else None,
            "max_left_lower_pchembl": float(np.max(lb)) if lb else None,
            "n_censored_gt": len(rb),
            "best_censored_upper_pchembl": float(np.min(rb)) if rb else None,
            "n_assays": len(assays_map.get(pid, set())),
        }
    return out


def fisher_or_woolf(a: int, b: int, c: int, d: int) -> tuple[float, float, float, float]:
    """Two-sided Fisher exact test and Woolf 95% CI (Haldane-Anscombe +0.5 only if zero cell)."""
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


def bootstrap_median_diff_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff_obs = float(np.median(x) - np.median(y))
    bx = rng.choice(x, size=(n_boot, len(x)), replace=True)
    by = rng.choice(y, size=(n_boot, len(y)), replace=True)
    diffs = np.median(bx, axis=1) - np.median(by, axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff_obs, float(lo), float(hi)


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array(pvals, dtype=np.float64)[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = min(prev, ranked[i] * n / rank)
        q[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(v) for v in out]


def main() -> None:
    # 1. Open Targets Genetics
    ot_rows = fetch_opentargets_genes()
    with (BASE_DIR / "mgll_opentargets_genetics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ot_rows[0].keys()))
        w.writeheader()
        w.writerows(ot_rows)

    def _fmt(s: str, nd: int = 3) -> str:
        return f"{float(s):.{nd}f}" if s != "" else "NA"

    print("=== OPEN TARGETS v4 GENETICS (6 ENDOCANNABINOID GENES) ===")
    for r in ot_rows:
        print(
            f"  {r['gene_symbol']:6s} ({r['ensembl_id']}) | LoF o/e={_fmt(r['gnomad_lof_oe'])} "
            f"LOEUF={_fmt(r['gnomad_lof_oe_upper_loeuf'])} pLI={_fmt(r['gnomad_lof_pli_score'])} "
            f"MisZ={_fmt(r['gnomad_mis_z'], 2)} | TopCNS={r['top_cns_disease_name']} ({_fmt(r['top_cns_disease_score'])}) "
            f"| Mendelian={r['mendelian_safety_anchor_name']} ({r['mendelian_safety_anchor_id']})"
        )

    # 2. ChEMBL Activities
    raw_acts: dict[str, list[dict[str, Any]]] = {}
    agg: dict[str, dict[str, dict[str, Any]]] = {}
    for sym, (tid, _) in CHEMBL_TARGETS.items():
        acts = fetch_chembl_activities(sym, tid)
        raw_acts[sym] = acts
        agg[sym] = aggregate_target_compounds(acts)
        n_ex = sum(1 for v in agg[sym].values() if v["median_pchembl"] is not None)
        n_left = sum(1 for v in agg[sym].values() if v["median_pchembl"] is None and v["median_left_lower_pchembl"] is not None)
        n_right = sum(1 for v in agg[sym].values() if v["median_pchembl"] is None and v["median_left_lower_pchembl"] is None and v["best_censored_upper_pchembl"] is not None)
        print(f"ChEMBL {sym:6s} ({tid}): {len(acts)} raw rows -> {n_ex} exact-pChEMBL (+ {n_left} left-censored '<' only, {n_right} right-censored '>' only)")

    # Report exact assay type breakdown on MGLL valid exact rows
    mgll_exact_act_types = Counter(
        a["standard_type"]
        for a in raw_acts["MGLL"]
        if a.get("data_validity_comment") is None
        and (a.get("standard_relation") or "").strip() == "="
        and a.get("pchembl_value") is not None
    )
    print("MGLL valid exact '=' measurement types:", dict(mgll_exact_act_types))

    # Build deduplicated MGLL exact '=' compound table AND left-censored '<'-only compound table
    mgll_records: list[dict[str, Any]] = []
    left_only_records: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []

    for pid, rec in sorted(agg["MGLL"].items()):
        mol = strip_salt_largest_frag(rec["smiles"])
        if mol is None:
            continue
        ha = mol.GetNumHeavyAtoms()
        if ha < 6:
            continue
        mw = float(Descriptors.MolWt(mol))
        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        broad_cls, strict_cls, smarts_hits, exp_cys_ser, exp_plus_urea = classify_smarts(mol)

        if rec["median_pchembl"] is not None:
            p_mgll = float(rec["median_pchembl"])
            le = 1.364 * p_mgll / ha
            lle = p_mgll - clogp
            item = {
                "parent_chembl_id": pid,
                "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "primary_document_id": rec["primary_document_id"],
                "smarts_class_broad": broad_cls,
                "smarts_class_strict": strict_cls,
                "smarts_expanded_cys_ser": "Putative_Covalent_Expanded" if exp_cys_ser else "NonCovalent_Reversible",
                "smarts_expanded_plus_urea": "Putative_Covalent_ExpandedPlusUrea" if exp_plus_urea else "NonCovalent_Reversible",
                "smarts_warheads": ";".join(smarts_hits) if smarts_hits else "NONE",
                "mgll_n_exact": rec["n_exact"],
                "mgll_median_pchembl": p_mgll,
                "heavy_atoms": ha,
                "mw": mw,
                "clogp": clogp,
                "tpsa": tpsa,
                "hbd": hbd,
                "hba": hba,
                "le_kcal_per_ha": le,
                "lle": lle,
            }
            mgll_records.append(item)

            for off_sym in ("FAAH", "ABHD6", "ABHD12"):
                off_rec = agg[off_sym].get(pid)
                if off_rec is None:
                    continue
                if off_rec["median_pchembl"] is not None:
                    dp = p_mgll - float(off_rec["median_pchembl"])
                    matched_rows.append({
                        "parent_chembl_id": pid,
                        "offtarget_gene": off_sym,
                        "offtarget_chembl_id": CHEMBL_TARGETS[off_sym][0],
                        "match_type": "Exact_Equal",
                        "smarts_class_broad": broad_cls,
                        "smarts_class_strict": strict_cls,
                        "smarts_warheads": item["smarts_warheads"],
                        "mgll_median_pchembl": fstr(p_mgll),
                        "offtarget_pchembl_or_bound": fstr(off_rec["median_pchembl"]),
                        "delta_pchembl_mgll_minus_offtarget": fstr(dp),
                        "fold_selectivity_mgll_over_offtarget": fstr(10.0 ** dp),
                        "selective_100fold_flag": str(dp >= 2.0),
                        "mw": fstr(mw),
                        "clogp": fstr(clogp),
                        "tpsa": fstr(tpsa),
                        "le_kcal_per_ha": fstr(le),
                        "lle": fstr(lle),
                    })
                elif off_rec["best_censored_upper_pchembl"] is not None:
                    dp_lb = p_mgll - float(off_rec["best_censored_upper_pchembl"])
                    matched_rows.append({
                        "parent_chembl_id": pid,
                        "offtarget_gene": off_sym,
                        "offtarget_chembl_id": CHEMBL_TARGETS[off_sym][0],
                        "match_type": "Censored_Offtarget_Inactive",
                        "smarts_class_broad": broad_cls,
                        "smarts_class_strict": strict_cls,
                        "smarts_warheads": item["smarts_warheads"],
                        "mgll_median_pchembl": fstr(p_mgll),
                        "offtarget_pchembl_or_bound": fstr(off_rec["best_censored_upper_pchembl"]),
                        "delta_pchembl_mgll_minus_offtarget": fstr(dp_lb),
                        "fold_selectivity_mgll_over_offtarget": fstr(10.0 ** dp_lb),
                        "selective_100fold_flag": str(dp_lb >= 2.0),
                        "mw": fstr(mw),
                        "clogp": fstr(clogp),
                        "tpsa": fstr(tpsa),
                        "le_kcal_per_ha": fstr(le),
                        "lle": fstr(lle),
                    })
        elif rec["median_left_lower_pchembl"] is not None:
            p_lb = float(rec["median_left_lower_pchembl"])
            p_lb_max = float(rec["max_left_lower_pchembl"])
            left_only_records.append({
                "parent_chembl_id": pid,
                "primary_document_id": rec["primary_document_id"],
                "smarts_class_broad": broad_cls,
                "smarts_class_strict": strict_cls,
                "smarts_warheads": ";".join(smarts_hits) if smarts_hits else "NONE",
                "n_left_lt": rec["n_left_lt"],
                "mgll_median_pchembl_lower_bound": p_lb,
                "mgll_max_pchembl_lower_bound": p_lb_max,
                "certain_ge_7": p_lb_max >= 7.0,
                "heavy_atoms": ha,
                "mw": mw,
                "clogp": clogp,
                "tpsa": tpsa,
                "lle_lower_bound": p_lb - clogp,
            })

    with (BASE_DIR / "mgll_chembl_selectivity_matched.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(matched_rows[0].keys()))
        w.writeheader()
        w.writerows(matched_rows)

    mgll_parent_csv = [
        {
            "parent_chembl_id": r["parent_chembl_id"],
            "primary_document_id": r["primary_document_id"],
            "smarts_class_broad": r["smarts_class_broad"],
            "smarts_class_strict": r["smarts_class_strict"],
            "smarts_expanded_cys_ser": r["smarts_expanded_cys_ser"],
            "smarts_expanded_plus_urea": r["smarts_expanded_plus_urea"],
            "smarts_warheads": r["smarts_warheads"],
            "mgll_n_exact": r["mgll_n_exact"],
            "mgll_median_pchembl": fstr(r["mgll_median_pchembl"]),
            "heavy_atoms": r["heavy_atoms"],
            "mw": fstr(r["mw"]),
            "clogp": fstr(r["clogp"]),
            "tpsa": fstr(r["tpsa"]),
            "le_kcal_per_ha": fstr(r["le_kcal_per_ha"]),
            "lle": fstr(r["lle"]),
        }
        for r in mgll_records
    ]
    with (BASE_DIR / "mgll_chembl_parents_dedup.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mgll_parent_csv[0].keys()))
        w.writeheader()
        w.writerows(mgll_parent_csv)

    left_csv = [
        {
            "parent_chembl_id": r["parent_chembl_id"],
            "primary_document_id": r["primary_document_id"],
            "smarts_class_broad": r["smarts_class_broad"],
            "smarts_class_strict": r["smarts_class_strict"],
            "smarts_warheads": r["smarts_warheads"],
            "n_left_lt": r["n_left_lt"],
            "mgll_median_pchembl_lower_bound": fstr(r["mgll_median_pchembl_lower_bound"]),
            "mgll_max_pchembl_lower_bound": fstr(r["mgll_max_pchembl_lower_bound"]),
            "certain_ge_7": str(r["certain_ge_7"]),
            "heavy_atoms": r["heavy_atoms"],
            "mw": fstr(r["mw"]),
            "clogp": fstr(r["clogp"]),
            "tpsa": fstr(r["tpsa"]),
            "lle_lower_bound": fstr(r["lle_lower_bound"]),
        }
        for r in left_only_records
    ]
    with (BASE_DIR / "mgll_chembl_left_censored_parents.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(left_csv[0].keys()))
        w.writeheader()
        w.writerows(left_csv)

    # 3. Statistical Comparisons & Sensitivity Analyses (mgll_chembl_mechanism_stats.csv)
    stat_rows: list[dict[str, Any]] = []

    def add_continuous_test(
        analysis_id: str,
        fdr_family: str,
        subset_label: str,
        metric: str,
        g1_name: str,
        g1_vals: np.ndarray,
        g2_name: str,
        g2_vals: np.ndarray,
    ) -> None:
        if len(g1_vals) < 2 or len(g2_vals) < 2:
            return
        _, pval = stats.mannwhitneyu(g1_vals, g2_vals, alternative="two-sided")
        diff_obs, ci_lo, ci_hi = bootstrap_median_diff_ci(g1_vals, g2_vals, n_boot=5000, seed=42)
        stat_rows.append({
            "analysis_id": analysis_id,
            "fdr_family": fdr_family,
            "test_type": "MannWhitneyU_MedianDiff",
            "subset_label": subset_label,
            "metric": metric,
            "group1_name": g1_name,
            "group1_n": len(g1_vals),
            "group1_summary": fstr(float(np.median(g1_vals))),
            "group1_iqr_or_rate": f"{float(np.percentile(g1_vals,25)):.6f};{float(np.percentile(g1_vals,75)):.6f}",
            "group2_name": g2_name,
            "group2_n": len(g2_vals),
            "group2_summary": fstr(float(np.median(g2_vals))),
            "group2_iqr_or_rate": f"{float(np.percentile(g2_vals,25)):.6f};{float(np.percentile(g2_vals,75)):.6f}",
            "effect_size_label": "median_diff_g1_minus_g2",
            "effect_size": fstr(diff_obs),
            "ci95_low": fstr(ci_lo),
            "ci95_high": fstr(ci_hi),
            "p_value": fstr(float(pval)),
            "bh_fdr_q": "",
        })

    def add_fisher_test(
        analysis_id: str,
        fdr_family: str,
        subset_label: str,
        metric: str,
        g1_name: str,
        g1_pos: int,
        g1_tot: int,
        g2_name: str,
        g2_pos: int,
        g2_tot: int,
    ) -> None:
        odds_r, ci_lo, ci_hi, pval = fisher_or_woolf(g1_pos, g1_tot - g1_pos, g2_pos, g2_tot - g2_pos)
        stat_rows.append({
            "analysis_id": analysis_id,
            "fdr_family": fdr_family,
            "test_type": "FisherExact_WoolfOR",
            "subset_label": subset_label,
            "metric": metric,
            "group1_name": g1_name,
            "group1_n": g1_tot,
            "group1_summary": str(g1_pos),
            "group1_iqr_or_rate": fstr(100.0 * g1_pos / max(1, g1_tot)),
            "group2_name": g2_name,
            "group2_n": g2_tot,
            "group2_summary": str(g2_pos),
            "group2_iqr_or_rate": fstr(100.0 * g2_pos / max(1, g2_tot)),
            "effect_size_label": "odds_ratio_g1_vs_g2",
            "effect_size": fstr(odds_r),
            "ci95_low": fstr(ci_lo),
            "ci95_high": fstr(ci_hi),
            "p_value": fstr(pval),
            "bh_fdr_q": "",
        })

    # A. Primary exact '=' family (Broad SMARTS, Strict Irrev Ablation, and Selectivity)
    for cls_col, tag, cov_label in [
        ("smarts_class_broad", "Broad_SMARTS", "Putative_Covalent_Electrophile"),
        ("smarts_class_strict", "Strict_Irrev_SMARTS_Ablation", "Putative_Covalent_Strict"),
    ]:
        noncov = [r for r in mgll_records if r[cls_col] == "NonCovalent_Reversible"]
        cov = [r for r in mgll_records if r[cls_col] == cov_label]

        for metric in ("mgll_median_pchembl", "le_kcal_per_ha", "lle", "mw", "clogp", "tpsa"):
            add_continuous_test(
                f"{tag}_{metric}",
                "Primary_Exact_28",
                f"ChEMBL_MGLL_{tag}",
                metric,
                "NonCovalent_Reversible",
                np.array([r[metric] for r in noncov], dtype=np.float64),
                cov_label,
                np.array([r[metric] for r in cov], dtype=np.float64),
            )

        for thresh_name, fn in [
            ("pChEMBL_ge_7.0", lambda r: r["mgll_median_pchembl"] >= 7.0),
            ("pChEMBL_ge_8.0", lambda r: r["mgll_median_pchembl"] >= 8.0),
            ("LLE_ge_4.0", lambda r: r["lle"] >= 4.0),
            ("LLE_ge_5.0", lambda r: r["lle"] >= 5.0),
        ]:
            add_fisher_test(
                f"{tag}_{thresh_name}",
                "Primary_Exact_28",
                f"ChEMBL_MGLL_{tag}",
                thresh_name,
                "NonCovalent_Reversible",
                sum(1 for r in noncov if fn(r)),
                len(noncov),
                cov_label,
                sum(1 for r in cov if fn(r)),
                len(cov),
            )

    for off_sym in ("FAAH", "ABHD6", "ABHD12"):
        for mode_label, allowed_types in [
            ("Exact_Equal", {"Exact_Equal"}),
            ("Exact_Plus_Censored_Sensitivity", {"Exact_Equal", "Censored_Offtarget_Inactive"}),
        ]:
            sub = [r for r in matched_rows if r["offtarget_gene"] == off_sym and r["match_type"] in allowed_types]
            nc_vals = np.array([float(r["delta_pchembl_mgll_minus_offtarget"]) for r in sub if r["smarts_class_broad"] == "NonCovalent_Reversible"], dtype=np.float64)
            cv_vals = np.array([float(r["delta_pchembl_mgll_minus_offtarget"]) for r in sub if r["smarts_class_broad"] == "Putative_Covalent_Electrophile"], dtype=np.float64)
            add_continuous_test(
                f"Selectivity_{off_sym}_{mode_label}",
                "Primary_Exact_28",
                f"Matched_{off_sym}_{mode_label}",
                "delta_pchembl_mgll_minus_offtarget",
                "NonCovalent_Reversible",
                nc_vals,
                "Putative_Covalent_Electrophile",
                cv_vals,
            )
            if len(nc_vals) >= 2 and len(cv_vals) >= 2:
                add_fisher_test(
                    f"Selectivity100x_{off_sym}_{mode_label}",
                    "Primary_Exact_28",
                    f"Matched_{off_sym}_{mode_label}",
                    "delta_pchembl_ge_2.0_100fold",
                    "NonCovalent_Reversible",
                    int(np.sum(nc_vals >= 2.0)),
                    len(nc_vals),
                    "Putative_Covalent_Electrophile",
                    int(np.sum(cv_vals >= 2.0)),
                    len(cv_vals),
                )

    # B. Left-Censoring (<X nM), Document-Clustering, Within-Document Simpson's Paradox & Expanded SMARTS Sensitivity
    comb_all = [
        {"broad": r["smarts_class_broad"], "p": r["mgll_median_pchembl"], "lle": r["lle"], "is_left": False, "certain_ge7": r["mgll_median_pchembl"] >= 7.0}
        for r in mgll_records
    ] + [
        {"broad": r["smarts_class_broad"], "p": r["mgll_median_pchembl_lower_bound"], "lle": r["lle_lower_bound"], "is_left": True, "certain_ge7": r["certain_ge_7"]}
        for r in left_only_records
    ]
    nc_comb = [r for r in comb_all if r["broad"] == "NonCovalent_Reversible"]
    cv_comb = [r for r in comb_all if r["broad"] != "NonCovalent_Reversible"]

    add_continuous_test(
        "LeftCens_Inclusive_All_pChEMBL",
        "Sensitivity_Bias_Audit",
        "ChEMBL_MGLL_ExactPlusLeftCensored",
        "mgll_pchembl_or_lower_bound",
        "NonCovalent_Reversible",
        np.array([r["p"] for r in nc_comb], dtype=np.float64),
        "Putative_Covalent_Electrophile",
        np.array([r["p"] for r in cv_comb], dtype=np.float64),
    )
    add_fisher_test(
        "LeftCens_Inclusive_All_pChEMBL_ge_7.0",
        "Sensitivity_Bias_Audit",
        "ChEMBL_MGLL_ExactPlusLeftCensored",
        "pChEMBL_ge_7.0_at_bound",
        "NonCovalent_Reversible",
        sum(1 for r in nc_comb if r["p"] >= 7.0),
        len(nc_comb),
        "Putative_Covalent_Electrophile",
        sum(1 for r in cv_comb if r["p"] >= 7.0),
        len(cv_comb),
    )
    comb_cert = [r for r in comb_all if (not r["is_left"]) or r["certain_ge7"]]
    nc_cert = [r for r in comb_cert if r["broad"] == "NonCovalent_Reversible"]
    cv_cert = [r for r in comb_cert if r["broad"] != "NonCovalent_Reversible"]
    add_fisher_test(
        "LeftCens_Inclusive_CertainOnly_pChEMBL_ge_7.0",
        "Sensitivity_Bias_Audit",
        "ChEMBL_MGLL_ExactPlusLeftCertainGe7",
        "pChEMBL_ge_7.0_certain",
        "NonCovalent_Reversible",
        sum(1 for r in nc_cert if r["certain_ge7"]),
        len(nc_cert),
        "Putative_Covalent_Electrophile",
        sum(1 for r in cv_cert if r["certain_ge7"]),
        len(cv_cert),
    )
    add_fisher_test(
        "LeftCens_Inclusive_All_LLE_ge_4.0",
        "Sensitivity_Bias_Audit",
        "ChEMBL_MGLL_ExactPlusLeftCensored",
        "LLE_ge_4.0_at_bound",
        "NonCovalent_Reversible",
        sum(1 for r in nc_comb if r["lle"] >= 4.0),
        len(nc_comb),
        "Putative_Covalent_Electrophile",
        sum(1 for r in cv_comb if r["lle"] >= 4.0),
        len(cv_comb),
    )

    # Expanded SMARTS sensitivity (Cys/Ser extra electrophiles & +NH-aryl ureas)
    for col_e, aid_e, cov_lbl_e in [
        ("smarts_expanded_cys_ser", "Expanded_CysSer_SMARTS_pChEMBL_ge_7.0", "Putative_Covalent_Expanded"),
        ("smarts_expanded_plus_urea", "Expanded_PlusUrea_SMARTS_pChEMBL_ge_7.0", "Putative_Covalent_ExpandedPlusUrea"),
    ]:
        nc_e = [r for r in mgll_records if r[col_e] == "NonCovalent_Reversible"]
        cv_e = [r for r in mgll_records if r[col_e] == cov_lbl_e]
        add_fisher_test(
            aid_e,
            "Sensitivity_Bias_Audit",
            f"ChEMBL_MGLL_{col_e}",
            "pChEMBL_ge_7.0",
            "NonCovalent_Reversible",
            sum(1 for r in nc_e if r["mgll_median_pchembl"] >= 7.0),
            len(nc_e),
            cov_lbl_e,
            sum(1 for r in cv_e if r["mgll_median_pchembl"] >= 7.0),
            len(cv_e),
        )

    # Excluding top 5 largest documents sensitivity
    by_prim_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mgll_records:
        by_prim_doc[r["primary_document_id"]].append(r)
    top5_docs = {d for d, _ in sorted(by_prim_doc.items(), key=lambda kv: -len(kv[1]))[:5]}
    no_top5 = [r for r in mgll_records if r["primary_document_id"] not in top5_docs]
    add_continuous_test(
        "ExclTop5Docs_Exact_pChEMBL",
        "Sensitivity_Bias_Audit",
        "ChEMBL_MGLL_ExclTop5Docs",
        "mgll_median_pchembl",
        "NonCovalent_Reversible",
        np.array([r["mgll_median_pchembl"] for r in no_top5 if r["smarts_class_broad"] == "NonCovalent_Reversible"], dtype=np.float64),
        "Putative_Covalent_Electrophile",
        np.array([r["mgll_median_pchembl"] for r in no_top5 if r["smarts_class_broad"] != "NonCovalent_Reversible"], dtype=np.float64),
    )

    # Within-document paired comparison across ALL ChEMBL documents with exact '=' records for both classes
    p_cls_map = {r["parent_chembl_id"]: r["smarts_class_broad"] for r in mgll_records}
    doc_parent_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for a in raw_acts["MGLL"]:
        if a.get("data_validity_comment") is not None:
            continue
        if (a.get("standard_relation") or "").strip() != "=" or a.get("pchembl_value") is None:
            continue
        pid = a.get("parent_molecule_chembl_id") or a.get("molecule_chembl_id")
        doc = a.get("document_chembl_id")
        if pid in p_cls_map and doc:
            doc_parent_vals[doc][pid].append(float(a["pchembl_value"]))

    wd_all_diffs: list[float] = []
    wd_all_nc_meds: list[float] = []
    wd_all_cv_meds: list[float] = []
    wd_ge3_diffs: list[float] = []
    wd_ge3_nc_meds: list[float] = []
    wd_ge3_cv_meds: list[float] = []
    for doc, pmap in sorted(doc_parent_vals.items()):
        nc_d = [float(np.median(v)) for p, v in pmap.items() if p_cls_map[p] == "NonCovalent_Reversible"]
        cv_d = [float(np.median(v)) for p, v in pmap.items() if p_cls_map[p] != "NonCovalent_Reversible"]
        if nc_d and cv_d:
            m_nc = float(np.median(nc_d))
            m_cv = float(np.median(cv_d))
            wd_all_nc_meds.append(m_nc)
            wd_all_cv_meds.append(m_cv)
            wd_all_diffs.append(m_nc - m_cv)
            if len(nc_d) >= 3 and len(cv_d) >= 3:
                wd_ge3_nc_meds.append(m_nc)
                wd_ge3_cv_meds.append(m_cv)
                wd_ge3_diffs.append(m_nc - m_cv)

    for wd_id, diffs_l, nc_m_l, cv_m_l in [
        ("WithinDoc_Paired_All23_pChEMBL", wd_all_diffs, wd_all_nc_meds, wd_all_cv_meds),
        ("WithinDoc_Paired_Ge3Each_n6_pChEMBL", wd_ge3_diffs, wd_ge3_nc_meds, wd_ge3_cv_meds),
    ]:
        arr_d = np.array(diffs_l, dtype=np.float64)
        n_cov_gt = int(np.sum(arr_d < 0))
        n_rev_gt = int(np.sum(arr_d > 0))
        p_sign = float(stats.binomtest(n_cov_gt, n_cov_gt + n_rev_gt, alternative="two-sided").pvalue)
        p_wilc = float(stats.wilcoxon(arr_d).pvalue)
        rng_wd = np.random.default_rng(42)
        b_wd = np.median(rng_wd.choice(arr_d, size=(5000, len(arr_d)), replace=True), axis=1)
        ci_lo, ci_hi = np.percentile(b_wd, [2.5, 97.5])
        stat_rows.append({
            "analysis_id": wd_id,
            "fdr_family": "Sensitivity_Bias_Audit",
            "test_type": "WithinDoc_Paired_SignWilcoxon",
            "subset_label": f"Paired_Docs_n{len(arr_d)}",
            "metric": "within_doc_median_delta_pchembl_rev_minus_cov",
            "group1_name": "WithinDoc_Rev_DocMedian",
            "group1_n": len(arr_d),
            "group1_summary": fstr(float(np.median(nc_m_l))),
            "group1_iqr_or_rate": f"Rev_gt_Cov={n_rev_gt}/{len(arr_d)}",
            "group2_name": "WithinDoc_Cov_DocMedian",
            "group2_n": len(arr_d),
            "group2_summary": fstr(float(np.median(cv_m_l))),
            "group2_iqr_or_rate": f"Cov_gt_Rev={n_cov_gt}/{len(arr_d)};wilcoxon_p={p_wilc:.6g}",
            "effect_size_label": "median_within_doc_diff_rev_minus_cov",
            "effect_size": fstr(float(np.median(arr_d))),
            "ci95_low": fstr(float(ci_lo)),
            "ci95_high": fstr(float(ci_hi)),
            "p_value": fstr(p_sign),
            "bh_fdr_q": "",
        })

    # Document-clustered bootstrap (5,000 draws across 87 primary documents, seed 42)
    doc_keys = sorted(by_prim_doc.keys())
    rng_cl = np.random.default_rng(42)
    boot_pdiff, boot_or7, boot_clogp, boot_orlle = [], [], [], []
    for _ in range(5000):
        chosen = rng_cl.choice(doc_keys, size=len(doc_keys), replace=True)
        nc_b, cv_b = [], []
        for dk in chosen:
            for r in by_prim_doc[dk]:
                if r["smarts_class_broad"] == "NonCovalent_Reversible":
                    nc_b.append(r)
                else:
                    cv_b.append(r)
        if len(nc_b) >= 5 and len(cv_b) >= 5:
            boot_pdiff.append(float(np.median([r["mgll_median_pchembl"] for r in nc_b]) - np.median([r["mgll_median_pchembl"] for r in cv_b])))
            boot_clogp.append(float(np.median([r["clogp"] for r in nc_b]) - np.median([r["clogp"] for r in cv_b])))
            a1 = sum(1 for r in nc_b if r["mgll_median_pchembl"] >= 7.0)
            b1 = len(nc_b) - a1
            c1 = sum(1 for r in cv_b if r["mgll_median_pchembl"] >= 7.0)
            d1 = len(cv_b) - c1
            if min(a1, b1, c1, d1) > 0:
                boot_or7.append((a1 * d1) / (b1 * c1))
            a2 = sum(1 for r in nc_b if r["lle"] >= 4.0)
            b2 = len(nc_b) - a2
            c2 = sum(1 for r in cv_b if r["lle"] >= 4.0)
            d2 = len(cv_b) - c2
            if min(a2, b2, c2, d2) > 0:
                boot_orlle.append((a2 * d2) / (b2 * c2))

    # Observed exact statistics for document-clustered bootstrap rows
    obs_nc = [r for r in mgll_records if r["smarts_class_broad"] == "NonCovalent_Reversible"]
    obs_cv = [r for r in mgll_records if r["smarts_class_broad"] != "NonCovalent_Reversible"]
    obs_pdiff = float(np.median([r["mgll_median_pchembl"] for r in obs_nc]) - np.median([r["mgll_median_pchembl"] for r in obs_cv]))
    obs_clogp = float(np.median([r["clogp"] for r in obs_nc]) - np.median([r["clogp"] for r in obs_cv]))
    obs_or7, _, _, _ = fisher_or_woolf(
        sum(1 for r in obs_nc if r["mgll_median_pchembl"] >= 7.0), sum(1 for r in obs_nc if r["mgll_median_pchembl"] < 7.0),
        sum(1 for r in obs_cv if r["mgll_median_pchembl"] >= 7.0), sum(1 for r in obs_cv if r["mgll_median_pchembl"] < 7.0),
    )
    obs_orlle, _, _, _ = fisher_or_woolf(
        sum(1 for r in obs_nc if r["lle"] >= 4.0), sum(1 for r in obs_nc if r["lle"] < 4.0),
        sum(1 for r in obs_cv if r["lle"] >= 4.0), sum(1 for r in obs_cv if r["lle"] < 4.0),
    )

    for cl_id, metric_c, obs_v, boot_arr, null_v, eff_lbl in [
        ("DocClusterBoot_pChEMBL", "mgll_median_pchembl", obs_pdiff, np.array(boot_pdiff), 0.0, "doc_clustered_median_diff"),
        ("DocClusterBoot_cLogP", "clogp", obs_clogp, np.array(boot_clogp), 0.0, "doc_clustered_median_diff"),
        ("DocClusterBoot_pChEMBL_ge_7.0", "pChEMBL_ge_7.0", obs_or7, np.array(boot_or7), 1.0, "doc_clustered_odds_ratio"),
        ("DocClusterBoot_LLE_ge_4.0", "LLE_ge_4.0", obs_orlle, np.array(boot_orlle), 1.0, "doc_clustered_odds_ratio"),
    ]:
        lo, hi = np.percentile(boot_arr, [2.5, 97.5])
        # Two-sided bootstrap p-value relative to null (0 for diff, 1 for OR)
        if null_v == 0.0:
            p_b = 2.0 * min(float(np.mean(boot_arr <= 0.0)), float(np.mean(boot_arr >= 0.0)))
        else:
            p_b = 2.0 * min(float(np.mean(boot_arr <= 1.0)), float(np.mean(boot_arr >= 1.0)))
        p_b = max(1.0 / (len(boot_arr) + 1.0), min(1.0, p_b))
        stat_rows.append({
            "analysis_id": cl_id,
            "fdr_family": "Sensitivity_Bias_Audit",
            "test_type": "DocClusteredBootstrap_87Docs",
            "subset_label": f"Exact_87PrimaryDocs",
            "metric": metric_c,
            "group1_name": "NonCovalent_Reversible",
            "group1_n": len(obs_nc),
            "group1_summary": str(len(doc_keys)),
            "group1_iqr_or_rate": f"n_docs={len(doc_keys)}",
            "group2_name": "Putative_Covalent_Electrophile",
            "group2_n": len(obs_cv),
            "group2_summary": str(len(boot_arr)),
            "group2_iqr_or_rate": "5000_cluster_draws",
            "effect_size_label": eff_lbl,
            "effect_size": fstr(obs_v),
            "ci95_low": fstr(float(lo)),
            "ci95_high": fstr(float(hi)),
            "p_value": fstr(p_b),
            "bh_fdr_q": "",
        })

    # Apply Benjamini-Hochberg FDR separately within each FDR family
    for fam in ("Primary_Exact_28", "Sensitivity_Bias_Audit"):
        fam_rows = [r for r in stat_rows if r["fdr_family"] == fam]
        qvals = bh_fdr([float(r["p_value"]) for r in fam_rows])
        for r, q in zip(fam_rows, qvals):
            r["bh_fdr_q"] = fstr(q)

    with (BASE_DIR / "mgll_chembl_mechanism_stats.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stat_rows[0].keys()))
        w.writeheader()
        w.writerows(stat_rows)

    print(f"\n=== MODULE 2 ChEMBL MECHANISM, CENSORING & SIMPSON'S PARADOX SUMMARY ===")
    nc_n = sum(1 for r in mgll_records if r["smarts_class_broad"] == "NonCovalent_Reversible")
    cv_n = len(mgll_records) - nc_n
    lc_cov = sum(1 for r in left_only_records if r["smarts_class_broad"] != "NonCovalent_Reversible")
    print(f"Exact '=' parents: N={len(mgll_records)} (Rev={nc_n}, Cov={cv_n}) across {len(doc_keys)} primary documents")
    print(f"Left-censored '<'-only parents: N={len(left_only_records)} (Cov={lc_cov} [{100*lc_cov/len(left_only_records):.1f}%], Rev={len(left_only_records)-lc_cov})")
    for r in stat_rows:
        print(
            f"  [{r['fdr_family'][:4]}] {r['analysis_id']:44s} | G1({r['group1_n']:4d})={r['group1_summary'][:6]:6s} "
            f"vs G2({r['group2_n']:4d})={r['group2_summary'][:6]:6s} | eff={float(r['effect_size']):+.3f} "
            f"[{float(r['ci95_low']):+.3f},{float(r['ci95_high']):+.3f}] | p={float(r['p_value']):.3g} q={float(r['bh_fdr_q']):.3g}"
        )


if __name__ == "__main__":
    main()
