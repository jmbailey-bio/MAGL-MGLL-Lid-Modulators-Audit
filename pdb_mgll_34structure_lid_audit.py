#!/usr/bin/env python3
"""Module 1: Complete 34-Structure Human MGLL (Q99685) Lid-Domain Conformational Gating,
Water-Mediated vs. Direct Oxyanion-Hole Engagement, Crystal-Form Stratification,
UniProt Canonical Verification, 160-Point Shrake-Rupley BSA Analysis (Raw + Size-Adjusted),
and Full-Length Cross-Family Serine Hydrolase Conservation with Null Permutation Baseline.

All raw RCSB PDB entries, mmCIF files, and UniProt FASTAs are cached in .cache/ so
every CSV regenerates deterministically offline. All numeric CSV columns store full
unrounded floating-point precision via repr().
"""

from __future__ import annotations

import csv
import json
import math
import socket
from collections import defaultdict
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import requests
import urllib3.util.connection as urllib3_cn
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy import stats

urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
RCSB_DIR = CACHE_DIR / "rcsb"
MMCIF_DIR = CACHE_DIR / "mmcif"
CCD_DIR = CACHE_DIR / "ccd"
UNIPROT_DIR = CACHE_DIR / "uniprot"
for d in (RCSB_DIR, MMCIF_DIR, CCD_DIR, UNIPROT_DIR):
    d.mkdir(parents=True, exist_ok=True)

PDB_IDS = [
    "3HJU", "3JW8", "3JWE", "3PE6", "4UUQ", "6AX1", "6BQ0", "5ZUN",
    "7L4T", "7L4U", "7L4W", "7L50", "7PRM", "7ZPG", "8AQF", "8PTC",
    "8PTQ", "8PTR", "9FY5", "9F8A", "9F8B", "9F8C", "9F8D", "8RVF",
    "9G4M", "9I3Y", "9I56", "9I5J", "9I9C", "9Q8D", "31HU", "31HW",
    "31HZ", "31JL",
]

UNIPROT_ACCS = {
    "MGLL": "Q99685",
    "FAAH": "O00519",
    "ABHD6": "Q9BV23",
    "ABHD12": "Q8N2K0",
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

SOLVENT_AND_BUFFERS = {
    "HOH", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PE4", "DMS", "ACT",
    "ACY", "CL", "NA", "MG", "ZN", "CA", "K", "BME", "DTT", "TRS", "MES",
    "HEP", "EPE", "MPD", "MRD", "CIT", "FMT", "NO3", "UNX", "BR", "IOD",
    "ACE", "NH2", "1PE", "P6G", "7PE", "PG4", "12P", "BU1", "IPA", "EOH",
    "MOH", "ACN", "IMD", "FLC", "OGA", "TLA", "TAR", "MLI", "SUC", "LDA",
    "BOG", "C8E", "LMT", "NAG", "MAN", "BMA", "GLC", "FUC", "PE8", "P33",
    "BTB", "E6E", "CXS", "CPS", "OLA", "PLM", "MYR", "STE", "OLC",
}

VDW_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "B": 1.92,
    "SE": 1.90, "SI": 2.10,
}

# Known engineered solubility/crystallization point mutations in human MGLL constructs
ENGINEERED_MGLL_MUTATIONS = {"K36A", "L169S", "L176S"}

# Operational lid domain (Pro129-Gly210, 82 aa) and amphipathic helix alpha4 (Thr157-Ala177, 21 aa)
LID_START, LID_END = 129, 210
HELIX_A4_START, HELIX_A4_END = 157, 177


def fstr(val: Any) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return ""
    if isinstance(val, (float, np.floating)):
        return repr(float(val))
    return str(val)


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


def fetch_uniprot_fasta(acc: str) -> str:
    path = UNIPROT_DIR / f"{acc}.fasta"
    if not path.exists():
        for url in (
            f"https://www.ebi.ac.uk/proteins/api/proteins/{acc}.fasta",
            f"https://rest.uniprot.org/uniprotkb/{acc}.fasta",
        ):
            try:
                r = requests.get(url, timeout=25)
                if r.status_code == 200 and r.text.startswith(">"):
                    path.write_text(r.text, encoding="utf-8")
                    break
            except Exception:
                continue
    if not path.exists():
        raise RuntimeError(f"Failed to download UniProt FASTA for {acc}")
    lines = path.read_text(encoding="utf-8").splitlines()
    return "".join(ln.strip() for ln in lines if ln and not ln.startswith(">"))


def fetch_pdb_assets(pdb_id: str) -> tuple[dict[str, Any], Path]:
    jpath = RCSB_DIR / f"{pdb_id}.json"
    cpath = MMCIF_DIR / f"{pdb_id}.cif"
    if not jpath.exists():
        r = requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", timeout=30)
        r.raise_for_status()
        jpath.write_text(r.text, encoding="utf-8")
    if not cpath.exists():
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60)
        r.raise_for_status()
        cpath.write_text(r.text, encoding="utf-8")
    return json.loads(jpath.read_text(encoding="utf-8")), cpath


def fetch_ccd_heavy_atoms(ccd_id: str) -> int | None:
    if not ccd_id or ccd_id == "NONE":
        return None
    p = CCD_DIR / f"{ccd_id}.json"
    if not p.exists():
        r = requests.get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_id}", timeout=20)
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
    d = json.loads(p.read_text(encoding="utf-8"))
    val = d.get("rcsb_chem_comp_info", {}).get("atom_count_heavy")
    return int(val) if val is not None else None


def primary_atoms(res: gemmi.Residue) -> list[gemmi.Atom]:
    """Select one primary conformer per heavy atom (altloc '' or highest-occupancy altloc)."""
    by_name: dict[str, list[gemmi.Atom]] = {}
    for a in res:
        if a.element == gemmi.Element("H") or a.element == gemmi.Element("D"):
            continue
        by_name.setdefault(a.name, []).append(a)
    selected: list[gemmi.Atom] = []
    for name in sorted(by_name):
        cands = by_name[name]
        if len(cands) == 1:
            selected.append(cands[0])
        else:
            cands.sort(key=lambda x: (0 if x.altloc == "\x00" else 1, -x.occ, x.altloc))
            selected.append(cands[0])
    return selected


def infer_canonical_offset(chain: gemmi.Chain, wt_seq: str) -> int:
    pol = [r for r in chain if r.entity_type == gemmi.EntityType.Polymer and r.name in AA3_TO_1]
    best_off, best_hits = 0, -1
    for off in range(-40, 41):
        hits = 0
        for r in pol:
            u = r.seqid.num + off
            if 1 <= u <= len(wt_seq) and AA3_TO_1[r.name] == wt_seq[u - 1]:
                hits += 1
        if hits > best_hits:
            best_hits, best_off = hits, off
    return best_off


def get_entity_sequence_mutations(cif_path: Path, wt_seq: str) -> list[str]:
    """Check full construct sequence in mmCIF _entity_poly_seq against canonical Q99685."""
    doc = gemmi.cif.read_file(str(cif_path))
    block = doc.sole_block()
    tbl = block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"])
    seq_by_ent: dict[str, list[tuple[int, str]]] = {}
    for row in tbl:
        ent = row[0]
        num = int(row[1])
        mon = row[2]
        seq_by_ent.setdefault(ent, []).append((num, mon))
    if not seq_by_ent:
        return []
    ent1 = seq_by_ent.get("1", next(iter(seq_by_ent.values())))
    by_pos: dict[int, str] = {}
    for num, mon in ent1:
        if num not in by_pos:
            by_pos[num] = mon
    best_off, best_hits = 0, -1
    for off in range(-60, 61):
        hits = 0
        for num, mon in by_pos.items():
            aa = AA3_TO_1.get(mon)
            u = num + off
            if aa and 1 <= u <= len(wt_seq) and aa == wt_seq[u - 1]:
                hits += 1
        if hits > best_hits:
            best_hits, best_off = hits, off
    ref_tbl = block.find("_struct_ref_seq.", ["db_align_beg", "db_align_end"])
    db_beg = min((int(r[0]) for r in ref_tbl if r[0].isdigit()), default=1)
    muts = []
    for num in sorted(by_pos):
        aa = AA3_TO_1.get(by_pos[num])
        u = num + best_off
        if aa and max(2, db_beg) <= u <= len(wt_seq) and aa != wt_seq[u - 1]:
            muts.append(f"{wt_seq[u - 1]}{u}{aa}")
    return muts


def fibonacci_sphere(n_points: int = 160) -> np.ndarray:
    """Deterministic golden-angle Fibonacci lattice on unit sphere."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.column_stack((x, y, z))


UNIT_SPHERE_160 = fibonacci_sphere(160)


def shrake_rupley_sasa(
    coords: np.ndarray,
    radii: np.ndarray,
    probe: float = 1.40,
    sphere_pts: np.ndarray = UNIT_SPHERE_160,
    subset_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Exact 160-point Fibonacci-sphere Shrake-Rupley SASA for heavy atoms."""
    n = len(coords)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    eff_r = radii + probe
    eval_idx = np.arange(n) if subset_indices is None else np.asarray(subset_indices, dtype=np.int64)
    out = np.zeros(len(eval_idx), dtype=np.float64)
    n_pts = sphere_pts.shape[0]
    area_factor = 4.0 * math.pi / n_pts

    for out_pos, i in enumerate(eval_idx):
        ci = coords[i]
        ri = eff_r[i]
        diff = coords - ci
        dist2 = np.einsum("ij,ij->i", diff, diff)
        rmax = ri + eff_r
        nbr_mask = (dist2 < rmax * rmax) & (np.arange(n) != i)
        if not np.any(nbr_mask):
            out[out_pos] = 4.0 * math.pi * ri * ri
            continue
        nbr_coords = coords[nbr_mask]
        nbr_r2 = eff_r[nbr_mask] ** 2
        pts = ci + ri * sphere_pts
        d = pts[:, None, :] - nbr_coords[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", d, d)
        exposed = ~np.any(d2 < nbr_r2[None, :], axis=1)
        out[out_pos] = area_factor * (ri * ri) * float(np.sum(exposed))
    return out


def compute_twosided_bsa(
    prot_coords: np.ndarray,
    prot_radii: np.ndarray,
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    probe: float = 1.40,
) -> tuple[float, float, float, float]:
    """Return (bsa_prot, bsa_lig, bsa_total_twosided, pct_lig_buried).
    Only protein atoms within 10.0 A of any ligand atom can change SASA upon binding.
    """
    n_lig = len(lig_coords)
    if n_lig == 0 or len(prot_coords) == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Restrict SASA re-evaluation to protein atoms within cutoff (exact mathematical identity
    # since max(r_i + r_j + 2*probe) <= 2.1 + 2.1 + 2.8 = 7.0 A < 10.0 A)
    d_pl = np.linalg.norm(prot_coords[:, None, :] - lig_coords[None, :, :], axis=2)
    near_prot_idx = np.where(np.min(d_pl, axis=1) < 10.0)[0]

    sasa_lig_free = shrake_rupley_sasa(lig_coords, lig_radii, probe=probe)
    sasa_prot_near_free = shrake_rupley_sasa(
        prot_coords, prot_radii, probe=probe, subset_indices=near_prot_idx
    )

    comb_coords = np.vstack([prot_coords, lig_coords])
    comb_radii = np.concatenate([prot_radii, lig_radii])
    n_prot = len(prot_coords)
    lig_comb_idx = np.arange(n_prot, n_prot + n_lig)

    sasa_prot_near_bound = shrake_rupley_sasa(
        comb_coords, comb_radii, probe=probe, subset_indices=near_prot_idx
    )
    sasa_lig_bound = shrake_rupley_sasa(
        comb_coords, comb_radii, probe=probe, subset_indices=lig_comb_idx
    )

    bsa_prot = float(np.sum(sasa_prot_near_free) - np.sum(sasa_prot_near_bound))
    bsa_lig = float(np.sum(sasa_lig_free) - np.sum(sasa_lig_bound))
    bsa_total = bsa_prot + bsa_lig
    lig_free_sum = float(np.sum(sasa_lig_free))
    pct_buried = (100.0 * bsa_lig / lig_free_sum) if lig_free_sum > 0 else 0.0
    return bsa_prot, bsa_lig, bsa_total, pct_buried


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (R, t_mobile_mean, t_target_mean) minimizing ||(mobile - tm) @ R + tt - target||."""
    tm = mobile.mean(axis=0)
    tt = target.mean(axis=0)
    P = mobile - tm
    Q = target - tt
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    return R, tm, tt


def apply_kabsch(pts: np.ndarray, R: np.ndarray, tm: np.ndarray, tt: np.ndarray) -> np.ndarray:
    return (pts - tm) @ R + tt


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def extract_chain_data(
    st: gemmi.Structure,
    chain_name: str,
    wt_seq: str,
    cif_path: Path,
) -> dict[str, Any]:
    ch = st[0][chain_name]
    off = infer_canonical_offset(ch, wt_seq)
    pol_residues = [r for r in ch if r.entity_type == gemmi.EntityType.Polymer]

    ca_coords: dict[int, np.ndarray] = {}
    res_map: dict[int, gemmi.Residue] = {}
    prot_coords_list: list[list[float]] = []
    prot_radii_list: list[float] = []
    prot_res_u: list[int] = []
    prot_bfactors: list[float] = []

    resolved_wt = 0
    resolved_muts: list[str] = []
    modified_mse = 0
    tag_res = 0
    unexpected_mismatches = 0

    for r in pol_residues:
        u = r.seqid.num + off
        if r.name not in AA3_TO_1:
            if 1 <= u <= len(wt_seq):
                unexpected_mismatches += 1
            else:
                tag_res += 1
            continue
        if not (1 <= u <= len(wt_seq)):
            tag_res += 1
            continue
        aa = AA3_TO_1[r.name]
        if r.name == "MSE":
            modified_mse += 1
        if aa == wt_seq[u - 1]:
            resolved_wt += 1
        else:
            mut = f"{wt_seq[u - 1]}{u}{aa}"
            resolved_muts.append(mut)
            if mut not in ENGINEERED_MGLL_MUTATIONS:
                unexpected_mismatches += 1

        res_map[u] = r
        atoms = primary_atoms(r)
        for a in atoms:
            el = a.element.name.upper()
            prot_coords_list.append([a.pos.x, a.pos.y, a.pos.z])
            prot_radii_list.append(VDW_RADII.get(el, 1.70))
            prot_res_u.append(u)
            prot_bfactors.append(float(a.b_iso))
            if a.name == "CA":
                ca_coords[u] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)

    construct_muts = get_entity_sequence_mutations(cif_path, wt_seq)
    missing_lid = [u for u in range(LID_START, LID_END + 1) if u not in ca_coords]
    missing_a4 = [u for u in range(HELIX_A4_START, HELIX_A4_END + 1) if u not in ca_coords]

    # Find catalytic Ser122 OG
    ser122 = res_map.get(122)
    ser122_og = None
    if ser122 is not None:
        for a in primary_atoms(ser122):
            if a.name == "OG":
                ser122_og = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)

    # Restrict _struct_conn covalent checks strictly to Ser122 OG -> non-polymer active-site ligand links
    # (prevents false positives from polymer backbone peptide bonds to modified MSE residues, e.g., 3JW8)
    ser122_auth_num = ser122.seqid.num if ser122 is not None else 122 - off
    cov_ligands: list[tuple[str, str, int, str]] = []
    for c in st.connections:
        if c.type != gemmi.ConnectionType.Covale:
            continue
        p1, p2 = c.partner1, c.partner2
        if (
            p1.chain_name == chain_name
            and p1.res_id.seqid.num == ser122_auth_num
            and p1.res_id.name == "SER"
            and p1.atom_name == "OG"
            and p2.res_id.name not in AA3_TO_1
            and p2.res_id.name not in SOLVENT_AND_BUFFERS
        ):
            cov_ligands.append((p2.chain_name, p2.res_id.name, p2.res_id.seqid.num, p2.atom_name))
        elif (
            p2.chain_name == chain_name
            and p2.res_id.seqid.num == ser122_auth_num
            and p2.res_id.name == "SER"
            and p2.atom_name == "OG"
            and p1.res_id.name not in AA3_TO_1
            and p1.res_id.name not in SOLVENT_AND_BUFFERS
        ):
            cov_ligands.append((p1.chain_name, p1.res_id.name, p1.res_id.seqid.num, p1.atom_name))

    # Locate active-site ligand (preferring non-solvent heavy-atom ligand closest to Ser122 OG within 10 A)
    best_lig = None
    best_lig_dist = 999.0
    best_lig_chain = None
    for c in st[0]:
        for r in c:
            if r.entity_type != gemmi.EntityType.NonPolymer or r.name == "HOH":
                continue
            if r.name in SOLVENT_AND_BUFFERS:
                continue
            atoms = primary_atoms(r)
            if len(atoms) < 10:
                continue
            if ser122_og is not None:
                dmin = min(float(np.linalg.norm(np.array([a.pos.x, a.pos.y, a.pos.z]) - ser122_og)) for a in atoms)
            else:
                dmin = 999.0
            if dmin < best_lig_dist:
                best_lig_dist = dmin
                best_lig = r
                best_lig_chain = c.name

    # If nearest ligand is >10 A away (e.g. unliganded chain B in 7L4T), mark as unbound for that chain
    if best_lig_dist > 10.0:
        best_lig = None
        best_lig_chain = None
        best_lig_dist = 999.0

    return {
        "chain": chain_name,
        "offset": off,
        "ca_coords": ca_coords,
        "res_map": res_map,
        "prot_coords": np.array(prot_coords_list, dtype=np.float64),
        "prot_radii": np.array(prot_radii_list, dtype=np.float64),
        "prot_res_u": np.array(prot_res_u, dtype=np.int64),
        "prot_bfactors": np.array(prot_bfactors, dtype=np.float64),
        "resolved_wt": resolved_wt,
        "resolved_muts": resolved_muts,
        "construct_muts": construct_muts,
        "modified_mse": modified_mse,
        "tag_res": tag_res,
        "unexpected_mismatches": unexpected_mismatches,
        "missing_lid": missing_lid,
        "missing_a4": missing_a4,
        "ser122_og": ser122_og,
        "cov_ligands": cov_ligands,
        "ligand": best_lig,
        "ligand_chain": best_lig_chain,
        "ser122_lig_dist": best_lig_dist if best_lig is not None else None,
    }


def compute_catalytic_and_oxyanion_geometry(
    st: gemmi.Structure,
    cdata: dict[str, Any],
    lig_res: gemmi.Residue | None,
) -> dict[str, Any]:
    res_map = cdata["res_map"]

    def get_atom_pos(u: int, atom_name: str) -> np.ndarray | None:
        r = res_map.get(u)
        if r is None:
            return None
        for a in primary_atoms(r):
            if a.name == atom_name:
                return np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
        return None

    ser_og = get_atom_pos(122, "OG")
    his_ne2 = get_atom_pos(269, "NE2")
    his_nd1 = get_atom_pos(269, "ND1")
    asp_od1 = get_atom_pos(239, "OD1")
    asp_od2 = get_atom_pos(239, "OD2")
    ala51_n = get_atom_pos(51, "N")
    met123_n = get_atom_pos(123, "N")

    d_ser_his = float(np.linalg.norm(ser_og - his_ne2)) if (ser_og is not None and his_ne2 is not None) else None
    d_his_asp = None
    if his_nd1 is not None:
        cands = [float(np.linalg.norm(his_nd1 - p)) for p in (asp_od1, asp_od2) if p is not None]
        if cands:
            d_his_asp = min(cands)

    d_ala51_acc = None
    d_met123_acc = None
    oxy_mode = "Apo"
    bw_id = ""
    bw_occ = None
    bw_bfac = None
    bw_d51 = None
    bw_d123 = None
    bw_dlig = None
    bw_lig_atom = ""

    if lig_res is not None:
        acc_pts = [
            np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
            for a in primary_atoms(lig_res)
            if a.element.name.upper() in {"O", "N", "F"}
        ]
        if acc_pts:
            if ala51_n is not None:
                d_ala51_acc = min(float(np.linalg.norm(ala51_n - p)) for p in acc_pts)
            if met123_n is not None:
                d_met123_acc = min(float(np.linalg.norm(met123_n - p)) for p in acc_pts)

        # Search for ordered bridging crystallographic waters (HOH <= 3.50 A from BOTH Ala51 N and Met123 N
        # AND <= 3.50 A from a ligand O/N H-bond acceptor)
        lig_on = [
            (a.name, np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64))
            for a in primary_atoms(lig_res)
            if a.element.name.upper() in {"O", "N"}
        ]
        best_bw = None
        if ala51_n is not None and met123_n is not None and lig_on:
            for ch in st[0]:
                for wr in ch:
                    if wr.name != "HOH":
                        continue
                    for wa in primary_atoms(wr):
                        wp = np.array([wa.pos.x, wa.pos.y, wa.pos.z], dtype=np.float64)
                        d51 = float(np.linalg.norm(wp - ala51_n))
                        d123 = float(np.linalg.norm(wp - met123_n))
                        if d51 <= 3.50 and d123 <= 3.50:
                            anm, dlig = min(((nm, float(np.linalg.norm(wp - lp))) for nm, lp in lig_on), key=lambda x: x[1])
                            if dlig <= 3.50:
                                score = d51 + d123 + dlig
                                if best_bw is None or score < best_bw[0]:
                                    best_bw = (score, f"HOH {wr.seqid.num}", float(wa.occ), float(wa.b_iso), d51, d123, dlig, anm)

        if d_ala51_acc is not None and d_ala51_acc <= 3.50:
            oxy_mode = "Direct_Oxyanion_HBond"
        elif best_bw is not None:
            oxy_mode = "Water_Mediated_Oxyanion"
            _, bw_id, bw_occ, bw_bfac, bw_d51, bw_d123, bw_dlig, bw_lig_atom = best_bw
        else:
            oxy_mode = "No_Oxyanion_Contact"

    ca = cdata["ca_coords"]

    def ca_dist(u1: int, u2: int) -> float | None:
        if u1 in ca and u2 in ca:
            return float(np.linalg.norm(ca[u1] - ca[u2]))
        return None

    return {
        "d_ser122_his269_A": d_ser_his,
        "d_his269_asp239_A": d_his_asp,
        "d_ala51N_lig_acc_A": d_ala51_acc,
        "d_met123N_lig_acc_A": d_met123_acc,
        "oxyanion_engagement_mode": oxy_mode,
        "bridging_water_id": bw_id,
        "bridging_water_occ": bw_occ,
        "bridging_water_bfactor_A2": bw_bfac,
        "bridging_water_d_ala51N_A": bw_d51,
        "bridging_water_d_met123N_A": bw_d123,
        "bridging_water_d_lig_acc_A": bw_dlig,
        "bridging_water_lig_atom": bw_lig_atom,
        "portal_Ala156_Leu213_CA_A": ca_dist(156, 213),
        "portal_Phe159_Leu213_CA_A": ca_dist(159, 213),
        "portal_Ala156_Leu241_CA_A": ca_dist(156, 241),
        "portal_Ile179_Leu241_CA_A": ca_dist(179, 241),
    }


def classify_crystal_form(sg: str, cell_a: float, cell_c: float) -> str:
    if sg == "C 2 2 21":
        if cell_c < 61.5 and cell_a >= 93.0:
            return "C2221_FormA_Closed"
        if cell_c < 61.5:
            return "C2221_FormB_c60"
        return "C2221_FormC_c62_63"
    return sg.replace(" ", "")


def compute_symmate_packing(
    st: gemmi.Structure,
    lig: gemmi.Residue,
    prot_coords: np.ndarray,
    prot_radii: np.ndarray,
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    bsa_monomer: float,
) -> tuple[int, float | None, float]:
    """Check crystallographic symmetry-mate polymer contacts (<4.5 A) and symmetry-mate delta BSA."""
    ns = gemmi.NeighborSearch(st[0], st.cell, 10.5).populate()
    sym_contacts_4p5 = 0
    min_sym_d = 999.0
    sym_atom_map: dict[tuple[int, str, int, str], tuple[np.ndarray, float]] = {}

    for a in primary_atoms(lig):
        marks = ns.find_atoms(a.pos, "\0", radius=10.0)
        for mk in marks:
            if mk.image_idx == 0:
                continue
            cra = mk.to_cra(st[0])
            if cra.residue.entity_type != gemmi.EntityType.Polymer:
                continue
            if cra.atom.element == gemmi.Element("H") or cra.atom.element == gemmi.Element("D"):
                continue
            pbc_pos = st.cell.find_nearest_pbc_position(a.pos, cra.atom.pos, mk.image_idx)
            d = float(pbc_pos.dist(a.pos))
            if d < 4.5:
                sym_contacts_4p5 += 1
                if d < min_sym_d:
                    min_sym_d = d
            if d < 10.0:
                key = (mk.image_idx, cra.chain.name, cra.residue.seqid.num, cra.atom.name)
                if key not in sym_atom_map:
                    el = cra.atom.element.name.upper()
                    sym_atom_map[key] = (
                        np.array([pbc_pos.x, pbc_pos.y, pbc_pos.z], dtype=np.float64),
                        VDW_RADII.get(el, 1.70),
                    )

    if not sym_atom_map:
        return 0, None, 0.0

    sym_coords = np.array([v[0] for v in sym_atom_map.values()], dtype=np.float64)
    sym_radii = np.array([v[1] for v in sym_atom_map.values()], dtype=np.float64)
    comb_p = np.vstack([prot_coords, sym_coords])
    comb_r = np.concatenate([prot_radii, sym_radii])
    _, _, bsa_with_sym, _ = compute_twosided_bsa(comb_p, comb_r, lig_coords, lig_radii)
    delta_sym_bsa = max(0.0, bsa_with_sym - bsa_monomer)
    return sym_contacts_4p5, (min_sym_d if min_sym_d < 999.0 else None), delta_sym_bsa


def run_cross_family_conservation(seqs: dict[str, str]) -> list[dict[str, Any]]:
    """Full-length global BLOSUM62 alignment extracting aligned lid (Pro129-Gly210) vs.
    non-lid alpha/beta-hydrolase core identity WITH a 1,000-draw random 82-aa permutation baseline.
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    annotations = {
        "MGLL": ("Q99685", "Ser122-Asp239-His269", "Ala51/Met123", "Pro129-Gly210 (82 aa, flexible amphipathic helix alpha4)", "Primary mouse-brain 2-AG hydrolase (~85% hydrolysis); reversible and covalent clinical target"),
        "FAAH": ("O00519", "Ser241-Ser217-Lys142 (amidase signature)", "Ile238/Gly239/Gly240/Ser241", "Distinct amidase-signature fold with membrane-binding alpha18/alpha19 helices", "Primary anandamide (AEA) hydrolase; clinical off-target comparator for electrophilic warheads"),
        "ABHD6": ("Q9BV23", "Ser148-Asp278-His306", "Phe80/Met149", "Divergent integral N-terminal TM-anchored cap insertion", "Minor postsynaptic 2-AG hydrolase (~4% mouse-brain hydrolysis); distinct active-site pocket"),
        "ABHD12": ("Q8N2K0", "Ser246-Asp333-His372", "Predicted oxyanion motif (AlphaFold)", "Lumenal/extracellular-facing alpha/beta hydrolase with N-terminal TM domain", "Lysophosphatidylserine & 2-AG hydrolase; biallelic LoF causes human PHARC neurodegeneration (OMIM:612674)"),
    }

    mgll_seq = seqs["MGLL"]
    n_mgll = len(mgll_seq)
    n_lid = LID_END - LID_START + 1  # 82
    n_core = n_mgll - n_lid          # 221
    rng = np.random.default_rng(42)

    rows = []
    for sym in ("MGLL", "FAAH", "ABHD6", "ABHD12"):
        s = seqs[sym]
        aln = aligner.align(mgll_seq, s)[0]
        aligned_a, aligned_b = aln[0], aln[1]

        m_pos_match = np.zeros(n_mgll, dtype=np.int64)
        m_idx = 0
        aligned_cols = 0
        for ca, cb in zip(aligned_a, aligned_b):
            if ca != "-":
                m_idx += 1
                if cb != "-":
                    aligned_cols += 1
                    if ca == cb:
                        m_pos_match[m_idx - 1] = 1

        tot_matches = int(np.sum(m_pos_match))
        lid_matches = int(np.sum(m_pos_match[LID_START - 1 : LID_END]))
        core_matches = tot_matches - lid_matches

        ident_mgll_pct = 100.0 * tot_matches / n_mgll
        ident_aligned_pct = 100.0 * tot_matches / max(1, aligned_cols)
        lid_ident_pct = 100.0 * lid_matches / n_lid
        core_ident_pct = 100.0 * core_matches / n_core

        _, p_lid_vs_core = stats.fisher_exact(
            [[lid_matches, n_lid - lid_matches], [core_matches, n_core - core_matches]],
            alternative="two-sided",
        )

        # 1,000 random 82-aa subsets across aligned MGLL positions (null permutation baseline)
        perm_ids = np.array(
            [100.0 * float(np.sum(m_pos_match[rng.choice(n_mgll, size=n_lid, replace=False)])) / n_lid for _ in range(1000)],
            dtype=np.float64,
        )
        null_mean = float(np.mean(perm_ids))
        null_lo, null_hi = np.percentile(perm_ids, [2.5, 97.5])
        p_perm_lower = (int(np.sum(perm_ids <= lid_ident_pct + 1e-12)) + 1.0) / 1001.0

        acc, triad, oxy, lid_arch, note = annotations[sym]
        rows.append({
            "gene_symbol": sym,
            "uniprot_accession": acc,
            "seq_length_aa": len(s),
            "blosum62_global_score": fstr(float(aln.score)),
            "global_identity_vs_mgll_pct": fstr(ident_mgll_pct),
            "aligned_col_identity_pct": fstr(ident_aligned_pct),
            "nonlid_core_identity_vs_mgll_pct": fstr(core_ident_pct),
            "lid_region_identity_vs_mgll_pct": fstr(lid_ident_pct),
            "lid_vs_core_fisher_p": fstr(float(p_lid_vs_core)),
            "null_perm82_mean_pct": fstr(null_mean),
            "null_perm82_ci95_low_pct": fstr(float(null_lo)),
            "null_perm82_ci95_high_pct": fstr(float(null_hi)),
            "lid_vs_null_perm_lower_p": fstr(float(p_perm_lower)),
            "catalytic_triad": triad,
            "oxyanion_hole": oxy,
            "lid_or_cap_architecture": lid_arch,
            "translational_selectivity_role": note,
        })
    return rows


def bootstrap_median_diff_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    obs = float(np.median(x) - np.median(y))
    bx = rng.choice(x, size=(n_boot, len(x)), replace=True)
    by = rng.choice(y, size=(n_boot, len(y)), replace=True)
    diffs = np.median(bx, axis=1) - np.median(by, axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def ols_size_adjusted_bsa(
    ha: np.ndarray, is_rev: np.ndarray, bsa: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> dict[str, float]:
    X = np.column_stack([np.ones(len(bsa)), ha, is_rev])
    beta, *_ = np.linalg.lstsq(X, bsa, rcond=None)
    resid = bsa - X @ beta
    df = len(bsa) - 3
    s2 = float(np.sum(resid * resid) / df)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    tval = float(beta[2] / se[2])
    pval = float(2.0 * stats.t.sf(abs(tval), df=df))

    rng = np.random.default_rng(seed)
    boot_b = []
    n = len(bsa)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.sum(is_rev[idx] == 1) < 2 or np.sum(is_rev[idx] == 0) < 2:
            continue
        Xb = X[idx]
        yb = bsa[idx]
        bb, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
        boot_b.append(float(bb[2]))
    lo, hi = np.percentile(boot_b, [2.5, 97.5])
    return {
        "beta_rev": float(beta[2]),
        "se_rev": float(se[2]),
        "beta_ha": float(beta[1]),
        "ols_p": pval,
        "boot_ci_low": float(lo),
        "boot_ci_high": float(hi),
    }


def main() -> None:
    seqs = {sym: fetch_uniprot_fasta(acc) for sym, acc in UNIPROT_ACCS.items()}
    wt_seq = seqs["MGLL"]
    assert len(wt_seq) == 303 and wt_seq[121] == "S" and wt_seq[238] == "D" and wt_seq[268] == "H"

    parsed: dict[str, dict[str, Any]] = {}
    verif_rows: list[dict[str, Any]] = []

    for pid in PDB_IDS:
        meta, cpath = fetch_pdb_assets(pid)
        st = gemmi.read_structure(str(cpath))
        poly_chains = [c.name for c in st[0] if any(r.entity_type == gemmi.EntityType.Polymer for r in c)]
        chain_objs: dict[str, dict[str, Any]] = {}
        for cname in poly_chains:
            cd = extract_chain_data(st, cname, wt_seq, cpath)
            chain_objs[cname] = cd
            assert cd["unexpected_mismatches"] == 0, f"Unexpected mismatch in {pid} chain {cname}!"
            verif_rows.append({
                "pdb_id": pid,
                "chain_id": cname,
                "uniprot_accession": "Q99685",
                "numbering_offset_to_canonical": cd["offset"],
                "resolved_canonical_residues": len(cd["res_map"]),
                "resolved_wt_residues": cd["resolved_wt"],
                "resolved_engineered_mutations": ";".join(cd["resolved_muts"]) if cd["resolved_muts"] else "WT",
                "construct_engineered_mutations": ";".join(cd["construct_muts"]) if cd["construct_muts"] else "WT",
                "modified_mse_residues": cd["modified_mse"],
                "purification_tag_residues": cd["tag_res"],
                "missing_lid_residues_129_210": len(cd["missing_lid"]),
                "missing_helix_a4_residues_157_177": len(cd["missing_a4"]),
                "unexpected_mismatches": cd["unexpected_mismatches"],
                "verification_status": "PASS",
            })

        primary_chain = "A" if "A" in chain_objs else poly_chains[0]
        rel_date = meta.get("rcsb_accession_info", {}).get("initial_release_date", "")[:10]
        res_list = meta.get("rcsb_entry_info", {}).get("resolution_combined", [None])
        resolution = float(res_list[0]) if res_list and res_list[0] is not None else float("nan")
        sg = st.spacegroup_hm or meta.get("symmetry", {}).get("space_group_name_hm", "")
        cell_a, cell_b, cell_c = float(st.cell.a), float(st.cell.b), float(st.cell.c)
        pmid = (
            meta.get("rcsb_primary_citation", {}).get("pdbx_database_id_PubMed")
            or meta.get("rcsb_entry_container_identifiers", {}).get("pubmed_id")
            or ""
        )
        title = meta.get("struct", {}).get("title", "")

        parsed[pid] = {
            "pdb_id": pid,
            "structure": st,
            "meta": meta,
            "release_date": rel_date,
            "resolution_A": resolution,
            "space_group": sg,
            "cell_a_A": cell_a,
            "cell_b_A": cell_b,
            "cell_c_A": cell_c,
            "crystal_form": classify_crystal_form(sg, cell_a, cell_c),
            "pmid": str(pmid) if pmid else "",
            "title": title,
            "poly_chains": poly_chains,
            "primary_chain": primary_chain,
            "chains": chain_objs,
            "primary": chain_objs[primary_chain],
        }

    # Common alpha/beta-hydrolase core CA residues across ALL 34 structures (10..128, 211..295)
    core_candidates = set(range(10, LID_START)) | set(range(LID_END + 1, 296))
    shared_core = sorted(
        set.intersection(*(set(parsed[pid]["primary"]["ca_coords"].keys()) for pid in PDB_IDS)) & core_candidates
    )
    print(f"Shared alpha/beta-hydrolase core CA residues across all 34 structures: {len(shared_core)}")

    ref_open = parsed["3HJU"]["primary"]["ca_coords"]
    ref_closed = parsed["3PE6"]["primary"]["ca_coords"]
    ref_open_core = np.array([ref_open[u] for u in shared_core])
    ref_closed_core = np.array([ref_closed[u] for u in shared_core])

    aligned_to_open: dict[str, dict[int, np.ndarray]] = {}
    summary_rows: list[dict[str, Any]] = []
    sasa_rows: list[dict[str, Any]] = []

    rng = np.random.default_rng(42)
    jitter_vecs = []
    while len(jitter_vecs) < 20:
        v = rng.uniform(-0.50, 0.50, size=3)
        if float(np.linalg.norm(v)) <= 0.50:
            jitter_vecs.append(v)
    jitter_vecs_arr = np.array(jitter_vecs, dtype=np.float64)

    for pid in sorted(PDB_IDS, key=lambda x: (parsed[x]["release_date"], x)):
        rec = parsed[pid]
        cd = rec["primary"]
        ca = cd["ca_coords"]
        st = rec["structure"]

        mob_core = np.array([ca[u] for u in shared_core])
        R_open, tm_open, tt_open = kabsch_align(mob_core, ref_open_core)
        R_cl, tm_cl, tt_cl = kabsch_align(mob_core, ref_closed_core)

        core_rmsd_open = rmsd(apply_kabsch(mob_core, R_open, tm_open, tt_open), ref_open_core)
        core_rmsd_closed = rmsd(apply_kabsch(mob_core, R_cl, tm_cl, tt_cl), ref_closed_core)

        al_map = {u: apply_kabsch(pt[None, :], R_open, tm_open, tt_open)[0] for u, pt in ca.items()}
        aligned_to_open[pid] = al_map

        lid_u = [u for u in range(LID_START, LID_END + 1) if u in ca and u in ref_open and u in ref_closed]
        a4_u = [u for u in range(HELIX_A4_START, HELIX_A4_END + 1) if u in ca and u in ref_open and u in ref_closed]

        lid_mob = np.array([ca[u] for u in lid_u])
        lid_rmsd_open = rmsd(apply_kabsch(lid_mob, R_open, tm_open, tt_open), np.array([ref_open[u] for u in lid_u]))
        lid_rmsd_closed = rmsd(apply_kabsch(lid_mob, R_cl, tm_cl, tt_cl), np.array([ref_closed[u] for u in lid_u]))

        if len(a4_u) >= 5:
            a4_mob = np.array([ca[u] for u in a4_u])
            a4_rmsd_open = rmsd(apply_kabsch(a4_mob, R_open, tm_open, tt_open), np.array([ref_open[u] for u in a4_u]))
            a4_rmsd_closed = rmsd(apply_kabsch(a4_mob, R_cl, tm_cl, tt_cl), np.array([ref_closed[u] for u in a4_u]))
        else:
            a4_rmsd_open = float("nan")
            a4_rmsd_closed = float("nan")

        # Chain B / multi-chain details
        chain_b_a4_rmsd_open = None
        chain_b_a4_rmsd_closed = None
        chain_b_missing_lid = None
        chain_b_ser122_dist = None
        if "B" in rec["chains"]:
            cb_rec = rec["chains"]["B"]
            cb = cb_rec["ca_coords"]
            chain_b_missing_lid = len(cb_rec["missing_lid"])
            chain_b_ser122_dist = cb_rec["ser122_lig_dist"]
            cb_core_u = [u for u in shared_core if u in cb]
            if len(cb_core_u) >= 150:
                Rb_o, tmb_o, ttb_o = kabsch_align(np.array([cb[u] for u in cb_core_u]), np.array([ref_open[u] for u in cb_core_u]))
                Rb_c, tmb_c, ttb_c = kabsch_align(np.array([cb[u] for u in cb_core_u]), np.array([ref_closed[u] for u in cb_core_u]))
                cb_a4_u = [u for u in range(HELIX_A4_START, HELIX_A4_END + 1) if u in cb and u in ref_open and u in ref_closed]
                if len(cb_a4_u) >= 5:
                    chain_b_a4_rmsd_open = rmsd(
                        apply_kabsch(np.array([cb[u] for u in cb_a4_u]), Rb_o, tmb_o, ttb_o),
                        np.array([ref_open[u] for u in cb_a4_u]),
                    )
                    chain_b_a4_rmsd_closed = rmsd(
                        apply_kabsch(np.array([cb[u] for u in cb_a4_u]), Rb_c, tmb_c, ttb_c),
                        np.array([ref_closed[u] for u in cb_a4_u]),
                    )

        all_chain_s122_dists = [
            rec["chains"][cn]["ser122_lig_dist"]
            for cn in rec["poly_chains"]
            if rec["chains"][cn]["ser122_lig_dist"] is not None
        ]
        all_chains_s122_min = min(all_chain_s122_dists) if all_chain_s122_dists else None
        all_chains_s122_max = max(all_chain_s122_dists) if all_chain_s122_dists else None

        # Strict coordinate-driven binding mode classification
        lig = cd["ligand"]
        ser_dist = cd["ser122_lig_dist"]
        has_covale_record = len(cd["cov_ligands"]) > 0
        if lig is None:
            binding_mode_broad = "Apo"
            binding_mode_fine = "Apo"
            lig_ccd = "NONE"
            lig_ha = 0
        else:
            lig_ccd = lig.name
            lig_ha = len(primary_atoms(lig))
            if has_covale_record or (ser_dist is not None and ser_dist <= 2.0):
                binding_mode_broad = "Covalent_Ser122"
                if has_covale_record:
                    binding_mode_fine = "Covalent_Irreversible"
                else:
                    binding_mode_fine = "Covalent_Reversible_Hemiketal"
            elif ser_dist is not None and ser_dist > 2.5:
                binding_mode_broad = "Reversible_NonCovalent"
                binding_mode_fine = "Reversible_NonCovalent"
            else:
                raise RuntimeError(f"Ambiguous Ser122 distance {ser_dist} for {pid}:{lig_ccd}")

        if math.isnan(a4_rmsd_open):
            lid_state = "Disordered_Alpha4"
        elif a4_rmsd_open < 2.2:
            lid_state = "Open"
        elif a4_rmsd_closed < 2.2:
            lid_state = "Closed"
        else:
            lid_state = "Intermediate"

        geom = compute_catalytic_and_oxyanion_geometry(st, cd, lig)

        bsa_prot = bsa_lig = bsa_tot = bsa_mean = bsa_per_ha = pct_buried = None
        bsa_core_only = delta_bsa_lid = lid_frac_pct = None
        jitter_mean = jitter_sd = jitter_cv = None
        lig_bf_mean = lig_bf_sd = lig_bf_min = lig_bf_max = None
        fixed_bf_flag = False
        min_noncov_dist = None
        n_lt_2p6 = 0
        asu_multimer_delta_bsa = 0.0
        sym_contacts = 0
        sym_min_d = None
        sym_delta_bsa = 0.0
        ccd_ha = fetch_ccd_heavy_atoms(lig_ccd) if lig is not None else None
        is_lg_trunc = False

        prot_bf_mean = float(np.mean(cd["prot_bfactors"]))

        if lig is not None:
            is_lg_trunc = (binding_mode_fine == "Covalent_Irreversible") and (
                (ccd_ha is not None and lig_ha < ccd_ha) or lig_ccd == "64D"
            )
            lig_atoms = primary_atoms(lig)
            lig_coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in lig_atoms], dtype=np.float64)
            lig_radii = np.array([VDW_RADII.get(a.element.name.upper(), 1.70) for a in lig_atoms], dtype=np.float64)
            lig_bfs = np.array([float(a.b_iso) for a in lig_atoms], dtype=np.float64)
            lig_bf_mean = float(np.mean(lig_bfs))
            lig_bf_sd = float(np.std(lig_bfs, ddof=1)) if len(lig_bfs) > 1 else 0.0
            lig_bf_min = float(np.min(lig_bfs))
            lig_bf_max = float(np.max(lig_bfs))
            fixed_bf_flag = lig_bf_sd < 0.01

            dmat = np.linalg.norm(cd["prot_coords"][:, None, :] - lig_coords[None, :, :], axis=2)
            if binding_mode_broad == "Covalent_Ser122":
                ser122_mask = cd["prot_res_u"] == 122
                noncov_dmat = dmat.copy()
                noncov_dmat[ser122_mask, :] = np.where(noncov_dmat[ser122_mask, :] <= 2.55, 999.0, noncov_dmat[ser122_mask, :])
                min_noncov_dist = float(np.min(noncov_dmat))
                n_lt_2p6 = int(np.sum(noncov_dmat < 2.60))
            else:
                min_noncov_dist = float(np.min(dmat))
                n_lt_2p6 = int(np.sum(dmat < 2.60))

            bsa_prot, bsa_lig, bsa_tot, pct_buried = compute_twosided_bsa(
                cd["prot_coords"], cd["prot_radii"], lig_coords, lig_radii
            )
            bsa_mean = 0.5 * bsa_tot
            bsa_per_ha = bsa_tot / lig_ha

            core_mask = (cd["prot_res_u"] < LID_START) | (cd["prot_res_u"] > LID_END)
            _, _, bsa_core_only, _ = compute_twosided_bsa(
                cd["prot_coords"][core_mask], cd["prot_radii"][core_mask], lig_coords, lig_radii
            )
            delta_bsa_lid = bsa_tot - bsa_core_only
            lid_frac_pct = 100.0 * delta_bsa_lid / bsa_tot if bsa_tot > 0 else 0.0

            j_vals = []
            for jv in jitter_vecs_arr:
                _, _, j_tot, _ = compute_twosided_bsa(
                    cd["prot_coords"], cd["prot_radii"], lig_coords + jv, lig_radii
                )
                j_vals.append(j_tot)
            jitter_mean = float(np.mean(j_vals))
            jitter_sd = float(np.std(j_vals, ddof=1))
            jitter_cv = 100.0 * jitter_sd / jitter_mean if jitter_mean > 0 else 0.0

            # ASU multimer neighbor ablation
            if len(rec["poly_chains"]) > 1:
                all_prot_c = np.vstack([rec["chains"][cn]["prot_coords"] for cn in rec["poly_chains"]])
                all_prot_r = np.concatenate([rec["chains"][cn]["prot_radii"] for cn in rec["poly_chains"]])
                _, _, bsa_asu, _ = compute_twosided_bsa(all_prot_c, all_prot_r, lig_coords, lig_radii)
                asu_multimer_delta_bsa = bsa_asu - bsa_tot

            # Crystallographic symmetry-mate neighbor check
            sym_contacts, sym_min_d, sym_delta_bsa = compute_symmate_packing(
                st, lig, cd["prot_coords"], cd["prot_radii"], lig_coords, lig_radii, bsa_tot
            )

            sasa_rows.append({
                "pdb_id": pid,
                "record_type": "Complex_Ligand",
                "ligand_ccd": lig_ccd,
                "binding_mode_broad": binding_mode_broad,
                "binding_mode_fine": binding_mode_fine,
                "oxyanion_engagement_mode": geom["oxyanion_engagement_mode"],
                "ligand_heavy_atoms": lig_ha,
                "ccd_heavy_atoms": ccd_ha if ccd_ha is not None else "",
                "is_leaving_group_truncated": str(is_lg_trunc),
                "ser122_og_dist_A": fstr(ser_dist),
                "min_noncov_dist_A": fstr(min_noncov_dist),
                "n_noncov_contacts_lt_2p6A": n_lt_2p6,
                "bsa_protein_A2": fstr(bsa_prot),
                "bsa_ligand_A2": fstr(bsa_lig),
                "bsa_total_twosided_A2": fstr(bsa_tot),
                "bsa_mean_A2": fstr(bsa_mean),
                "bsa_per_heavy_atom_A2": fstr(bsa_per_ha),
                "pct_ligand_surface_buried": fstr(pct_buried),
                "bsa_core_only_twosided_A2": fstr(bsa_core_only),
                "delta_bsa_lid_ablation_A2": fstr(delta_bsa_lid),
                "lid_burial_fraction_pct": fstr(lid_frac_pct),
                "asu_multimer_delta_bsa_A2": fstr(asu_multimer_delta_bsa),
                "symmate_polymer_contacts_lt4p5A": sym_contacts,
                "symmate_min_dist_A": fstr(sym_min_d),
                "symmate_delta_bsa_A2": fstr(sym_delta_bsa),
                "jitter_n": 20,
                "jitter_bsa_mean_A2": fstr(jitter_mean),
                "jitter_bsa_sd_A2": fstr(jitter_sd),
                "jitter_cv_pct": fstr(jitter_cv),
                "lig_bfactor_mean": fstr(lig_bf_mean),
                "lig_bfactor_sd": fstr(lig_bf_sd),
                "lig_bfactor_min": fstr(lig_bf_min),
                "lig_bfactor_max": fstr(lig_bf_max),
                "prot_bfactor_mean": fstr(prot_bf_mean),
                "fixed_bfactor_flag": str(fixed_bf_flag),
            })

        summary_rows.append({
            "pdb_id": pid,
            "release_date": rec["release_date"],
            "resolution_A": fstr(rec["resolution_A"]),
            "space_group": rec["space_group"],
            "cell_a_A": fstr(rec["cell_a_A"]),
            "cell_b_A": fstr(rec["cell_b_A"]),
            "cell_c_A": fstr(rec["cell_c_A"]),
            "crystal_form": rec["crystal_form"],
            "pmid": rec["pmid"],
            "n_chains_asu": len(rec["poly_chains"]),
            "primary_chain": rec["primary_chain"],
            "construct_mutations": ";".join(cd["construct_muts"]) if cd["construct_muts"] else "WT",
            "is_wildtype_construct": str(len(cd["construct_muts"]) == 0),
            "ligand_ccd": lig_ccd,
            "ligand_heavy_atoms": lig_ha,
            "has_struct_conn_covale": str(has_covale_record),
            "ser122_og_dist_A": fstr(ser_dist),
            "all_chains_ser122_min_A": fstr(all_chains_s122_min),
            "all_chains_ser122_max_A": fstr(all_chains_s122_max),
            "binding_mode_broad": binding_mode_broad,
            "binding_mode_fine": binding_mode_fine,
            "oxyanion_engagement_mode": geom["oxyanion_engagement_mode"],
            "bridging_water_id": geom["bridging_water_id"],
            "bridging_water_occ": fstr(geom["bridging_water_occ"]),
            "bridging_water_bfactor_A2": fstr(geom["bridging_water_bfactor_A2"]),
            "bridging_water_d_ala51N_A": fstr(geom["bridging_water_d_ala51N_A"]),
            "bridging_water_d_met123N_A": fstr(geom["bridging_water_d_met123N_A"]),
            "bridging_water_d_lig_acc_A": fstr(geom["bridging_water_d_lig_acc_A"]),
            "bridging_water_lig_atom": geom["bridging_water_lig_atom"],
            "lid_state": lid_state,
            "core_rmsd_vs_3HJU_A": fstr(core_rmsd_open),
            "core_rmsd_vs_3PE6_A": fstr(core_rmsd_closed),
            "lid_all_rmsd_vs_3HJU_A": fstr(lid_rmsd_open),
            "lid_all_rmsd_vs_3PE6_A": fstr(lid_rmsd_closed),
            "lid_a4_resolved_count": len(a4_u),
            "lid_a4_rmsd_vs_3HJU_A": fstr(a4_rmsd_open),
            "lid_a4_rmsd_vs_3PE6_A": fstr(a4_rmsd_closed),
            "chain_b_a4_rmsd_vs_3HJU_A": fstr(chain_b_a4_rmsd_open),
            "chain_b_a4_rmsd_vs_3PE6_A": fstr(chain_b_a4_rmsd_closed),
            "chain_b_missing_lid_count": "" if chain_b_missing_lid is None else str(chain_b_missing_lid),
            "chain_b_ser122_lig_dist_A": fstr(chain_b_ser122_dist),
            "portal_Ala156_Leu213_CA_A": fstr(geom["portal_Ala156_Leu213_CA_A"]),
            "portal_Phe159_Leu213_CA_A": fstr(geom["portal_Phe159_Leu213_CA_A"]),
            "portal_Ala156_Leu241_CA_A": fstr(geom["portal_Ala156_Leu241_CA_A"]),
            "portal_Ile179_Leu241_CA_A": fstr(geom["portal_Ile179_Leu241_CA_A"]),
            "d_ser122_his269_A": fstr(geom["d_ser122_his269_A"]),
            "d_his269_asp239_A": fstr(geom["d_his269_asp239_A"]),
            "d_ala51N_lig_acc_A": fstr(geom["d_ala51N_lig_acc_A"]),
            "d_met123N_lig_acc_A": fstr(geom["d_met123N_lig_acc_A"]),
            "bsa_total_twosided_A2": fstr(bsa_tot),
            "bsa_per_heavy_atom_A2": fstr(bsa_per_ha),
            "lid_burial_fraction_pct": fstr(lid_frac_pct),
            "pct_ligand_surface_buried": fstr(pct_buried),
            "prot_bfactor_mean": fstr(prot_bf_mean),
            "lig_bfactor_mean": fstr(lig_bf_mean),
        })

    # Explicit small-fragment geometric baseline controls: glycerol (GOL) in apo 3HJU and ethylene glycol (EDO) in 31JL
    for nc_pid, nc_ccd, nc_label in [("3HJU", "GOL", "NegativeControl_Buffer_Apo"), ("31JL", "EDO", "NegativeControl_Cryoprotectant")]:
        rec = parsed[nc_pid]
        cd = rec["primary"]
        st = rec["structure"]
        best_nc = None
        best_nc_d = 999.0
        for r in st[0][rec["primary_chain"]]:
            if r.entity_type == gemmi.EntityType.NonPolymer and r.name == nc_ccd:
                atoms = primary_atoms(r)
                dmin = min(float(np.linalg.norm(np.array([a.pos.x, a.pos.y, a.pos.z]) - cd["ser122_og"])) for a in atoms)
                if dmin < best_nc_d:
                    best_nc_d = dmin
                    best_nc = r
        if best_nc is not None:
            nc_atoms = primary_atoms(best_nc)
            nc_coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in nc_atoms], dtype=np.float64)
            nc_radii = np.array([VDW_RADII.get(a.element.name.upper(), 1.70) for a in nc_atoms], dtype=np.float64)
            nc_bfs = np.array([float(a.b_iso) for a in nc_atoms], dtype=np.float64)
            bp, bl, bt, pb = compute_twosided_bsa(cd["prot_coords"], cd["prot_radii"], nc_coords, nc_radii)
            core_mask = (cd["prot_res_u"] < LID_START) | (cd["prot_res_u"] > LID_END)
            _, _, bcore, _ = compute_twosided_bsa(cd["prot_coords"][core_mask], cd["prot_radii"][core_mask], nc_coords, nc_radii)
            dlid = bt - bcore
            lfrac = 100.0 * dlid / bt if bt > 0 else 0.0
            dmat = np.linalg.norm(cd["prot_coords"][:, None, :] - nc_coords[None, :, :], axis=2)
            j_vals = [compute_twosided_bsa(cd["prot_coords"], cd["prot_radii"], nc_coords + jv, nc_radii)[2] for jv in jitter_vecs_arr]
            jm = float(np.mean(j_vals))
            jsd = float(np.std(j_vals, ddof=1))
            sasa_rows.append({
                "pdb_id": nc_pid,
                "record_type": nc_label,
                "ligand_ccd": nc_ccd,
                "binding_mode_broad": "Negative_Control",
                "binding_mode_fine": nc_label,
                "oxyanion_engagement_mode": "Small_Fragment_Control",
                "ligand_heavy_atoms": len(nc_atoms),
                "ccd_heavy_atoms": len(nc_atoms),
                "is_leaving_group_truncated": "False",
                "ser122_og_dist_A": fstr(best_nc_d),
                "min_noncov_dist_A": fstr(float(np.min(dmat))),
                "n_noncov_contacts_lt_2p6A": int(np.sum(dmat < 2.60)),
                "bsa_protein_A2": fstr(bp),
                "bsa_ligand_A2": fstr(bl),
                "bsa_total_twosided_A2": fstr(bt),
                "bsa_mean_A2": fstr(0.5 * bt),
                "bsa_per_heavy_atom_A2": fstr(bt / len(nc_atoms)),
                "pct_ligand_surface_buried": fstr(pb),
                "bsa_core_only_twosided_A2": fstr(bcore),
                "delta_bsa_lid_ablation_A2": fstr(dlid),
                "lid_burial_fraction_pct": fstr(lfrac),
                "asu_multimer_delta_bsa_A2": fstr(0.0),
                "symmate_polymer_contacts_lt4p5A": 0,
                "symmate_min_dist_A": "",
                "symmate_delta_bsa_A2": fstr(0.0),
                "jitter_n": 20,
                "jitter_bsa_mean_A2": fstr(jm),
                "jitter_bsa_sd_A2": fstr(jsd),
                "jitter_cv_pct": fstr(100.0 * jsd / jm if jm > 0 else 0.0),
                "lig_bfactor_mean": fstr(float(np.mean(nc_bfs))),
                "lig_bfactor_sd": fstr(float(np.std(nc_bfs, ddof=1))),
                "lig_bfactor_min": fstr(float(np.min(nc_bfs))),
                "lig_bfactor_max": fstr(float(np.max(nc_bfs))),
                "prot_bfactor_mean": fstr(float(np.mean(cd["prot_bfactors"]))),
                "fixed_bfactor_flag": str(float(np.std(nc_bfs, ddof=1)) < 0.01),
            })

    # Per-residue delta CA across canonical Q99685 (1..303) vs open apo 3HJU
    compare_pdbs = ["3PE6", "31JL", "8AQF", "6BQ0", "9I3Y", "8PTC"]
    motion_rows = []
    for u in range(1, len(wt_seq) + 1):
        region = "Helix_alpha4" if HELIX_A4_START <= u <= HELIX_A4_END else ("Lid_Other" if LID_START <= u <= LID_END else "AlphaBeta_Core")
        row: dict[str, Any] = {
            "uniprot_resnum": u,
            "wt_aa": wt_seq[u - 1],
            "domain_region": region,
        }
        p0 = aligned_to_open["3HJU"].get(u)
        for cp in compare_pdbs:
            pc = aligned_to_open[cp].get(u)
            d = float(np.linalg.norm(pc - p0)) if (p0 is not None and pc is not None) else None
            row[f"delta_ca_{cp}_vs_3HJU_A"] = fstr(d)
        all_d = [
            float(np.linalg.norm(aligned_to_open[pid][u] - p0))
            for pid in PDB_IDS
            if p0 is not None and u in aligned_to_open[pid]
        ]
        row["mean_delta_ca_all34_A"] = fstr(float(np.mean(all_d))) if all_d else ""
        row["max_delta_ca_all34_A"] = fstr(float(np.max(all_d))) if all_d else ""
        motion_rows.append(row)

    # Cross-family conservation (full-length global + lid vs core + 1000-perm null)
    cons_rows = run_cross_family_conservation(seqs)

    # Comprehensive structural statistics table (mgll_structural_stats.csv)
    struct_stats: list[dict[str, Any]] = []

    def vals(rows_in: list[dict[str, Any]], key: str, predicate) -> np.ndarray:
        return np.array([float(r[key]) for r in rows_in if predicate(r) and r[key] != ""], dtype=np.float64)

    def add_mwu(
        test_id: str, family: str, metric: str,
        g1_lbl: str, g1: np.ndarray, g2_lbl: str, g2: np.ndarray,
    ) -> None:
        _, pval = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        diff_obs, ci_lo, ci_hi = bootstrap_median_diff_ci(g1, g2, n_boot=5000, seed=42)
        struct_stats.append({
            "test_id": test_id,
            "test_family": family,
            "metric": metric,
            "group1_label": g1_lbl,
            "group1_n": len(g1),
            "group1_median": fstr(float(np.median(g1))),
            "group2_label": g2_lbl,
            "group2_n": len(g2),
            "group2_median": fstr(float(np.median(g2))),
            "effect_estimate": fstr(diff_obs),
            "ci95_low": fstr(ci_lo),
            "ci95_high": fstr(ci_hi),
            "p_value": fstr(float(pval)),
            "bh_fdr_q": "",
        })

    # Crystal-form tests (C2221 Form B vs Form C, plus within-form rev vs cov)
    add_mwu(
        "C2221_FormB_vs_FormC_a4_vs_3PE6", "Crystal_Form", "lid_a4_rmsd_vs_3PE6_A",
        "C2221_FormB_c60", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r: r["crystal_form"] == "C2221_FormB_c60"),
        "C2221_FormC_c62_63", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r: r["crystal_form"] == "C2221_FormC_c62_63"),
    )
    add_mwu(
        "Within_FormB_Rev_vs_Cov_a4_vs_3PE6", "Crystal_Form", "lid_a4_rmsd_vs_3PE6_A",
        "FormB_Reversible", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r: r["crystal_form"] == "C2221_FormB_c60" and r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "FormB_Covalent", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r: r["crystal_form"] == "C2221_FormB_c60" and r["binding_mode_broad"] == "Covalent_Ser122"),
    )
    add_mwu(
        "Within_FormC_Rev_vs_Cov_a4_vs_3PE6", "Crystal_Form", "lid_a4_rmsd_vs_3PE6_A",
        "FormC_Reversible", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r: r["crystal_form"] == "C2221_FormC_c62_63" and r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "FormC_Covalent", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r: r["crystal_form"] == "C2221_FormC_c62_63" and r["binding_mode_broad"] == "Covalent_Ser122"),
    )

    # Helix alpha4 RMSD vs 3PE6: All-resolved, Common 21/21 resolved, and 3xMut-only
    for tag, pred_base in [
        ("AllResolved", lambda r: True),
        ("Common21of21", lambda r: int(r["lid_a4_resolved_count"]) == 21),
        ("TripleMutantOnly", lambda r: r["construct_mutations"] != "WT"),
    ]:
        add_mwu(
            f"Alpha4_3PE6_{tag}_Rev_vs_CovAll", "Alpha4_Gating", "lid_a4_rmsd_vs_3PE6_A",
            "Reversible_NonCovalent", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r, pb=pred_base: pb(r) and r["binding_mode_broad"] == "Reversible_NonCovalent"),
            "Covalent_Ser122_All", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r, pb=pred_base: pb(r) and r["binding_mode_broad"] == "Covalent_Ser122"),
        )
        add_mwu(
            f"Alpha4_3PE6_{tag}_Rev_vs_CovIrr", "Alpha4_Gating", "lid_a4_rmsd_vs_3PE6_A",
            "Reversible_NonCovalent", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r, pb=pred_base: pb(r) and r["binding_mode_broad"] == "Reversible_NonCovalent"),
            "Covalent_Irreversible", vals(summary_rows, "lid_a4_rmsd_vs_3PE6_A", lambda r, pb=pred_base: pb(r) and r["binding_mode_fine"] == "Covalent_Irreversible"),
        )

    # All 4 portal distance metrics with BH-FDR across the 4-metric family (All structures & 3xMut-only)
    portal_cols = [
        "portal_Ala156_Leu241_CA_A",
        "portal_Ala156_Leu213_CA_A",
        "portal_Phe159_Leu213_CA_A",
        "portal_Ile179_Leu241_CA_A",
    ]
    for p_family, p_base, c_pred, c_lbl in [
        ("Portal_4Metrics_Rev_vs_CovAll", lambda r: True, lambda r: r["binding_mode_broad"] == "Covalent_Ser122", "Covalent_Ser122_All"),
        ("Portal_4Metrics_Rev_vs_CovIrr", lambda r: True, lambda r: r["binding_mode_fine"] == "Covalent_Irreversible", "Covalent_Irreversible"),
        ("Portal_4Metrics_3xMut_Rev_vs_CovAll", lambda r: r["construct_mutations"] != "WT", lambda r: r["binding_mode_broad"] == "Covalent_Ser122", "3xMut_Covalent_All"),
    ]:
        start_i = len(struct_stats)
        for pcol in portal_cols:
            add_mwu(
                f"{p_family}_{pcol}", p_family, pcol,
                "Reversible_NonCovalent", vals(summary_rows, pcol, lambda r, pb=p_base: pb(r) and r["binding_mode_broad"] == "Reversible_NonCovalent"),
                c_lbl, vals(summary_rows, pcol, lambda r, pb=p_base, cp=c_pred: pb(r) and cp(r)),
            )
        fam_q = bh_fdr([float(r["p_value"]) for r in struct_stats[start_i:]])
        for r, qv in zip(struct_stats[start_i:], fam_q):
            r["bh_fdr_q"] = fstr(qv)

    # BSA analyses: raw, heavy atoms, BSA/HA, size-matched 23-30 HA, 3xMut-only, paper-level, OLS size-adjusted
    cx_rows = [r for r in sasa_rows if r["record_type"] == "Complex_Ligand"]
    mut3_pids = {r["pdb_id"] for r in summary_rows if r["construct_mutations"] != "WT"}
    pmid_by_pid = {r["pdb_id"]: (r["pmid"] or r["pdb_id"]) for r in summary_rows}

    add_mwu(
        "BSA_Raw_Rev_vs_CovIrr", "BSA_Burial", "bsa_total_twosided_A2",
        "Reversible_NonCovalent", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "Covalent_Irreversible", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["binding_mode_fine"] == "Covalent_Irreversible"),
    )
    add_mwu(
        "BSA_Raw_Rev_vs_CovAll", "BSA_Burial", "bsa_total_twosided_A2",
        "Reversible_NonCovalent", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "Covalent_Ser122_All", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["binding_mode_broad"] == "Covalent_Ser122"),
    )
    add_mwu(
        "BSA_HeavyAtoms_Rev_vs_CovIrr", "BSA_SizeControl", "ligand_heavy_atoms",
        "Reversible_NonCovalent", vals(cx_rows, "ligand_heavy_atoms", lambda r: r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "Covalent_Irreversible", vals(cx_rows, "ligand_heavy_atoms", lambda r: r["binding_mode_fine"] == "Covalent_Irreversible"),
    )
    add_mwu(
        "BSA_PerHeavyAtom_Rev_vs_CovIrr", "BSA_SizeControl", "bsa_per_heavy_atom_A2",
        "Reversible_NonCovalent", vals(cx_rows, "bsa_per_heavy_atom_A2", lambda r: r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "Covalent_Irreversible", vals(cx_rows, "bsa_per_heavy_atom_A2", lambda r: r["binding_mode_fine"] == "Covalent_Irreversible"),
    )
    add_mwu(
        "BSA_SizeMatched_23to30HA_Rev_vs_CovIrr", "BSA_SizeControl", "bsa_total_twosided_A2",
        "Rev_23to30HA", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["binding_mode_broad"] == "Reversible_NonCovalent" and 23 <= int(r["ligand_heavy_atoms"]) <= 30),
        "CovIrr_23to30HA", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["binding_mode_fine"] == "Covalent_Irreversible" and 23 <= int(r["ligand_heavy_atoms"]) <= 30),
    )
    add_mwu(
        "BSA_3xMutOnly_Rev_vs_CovIrr", "BSA_SizeControl", "bsa_total_twosided_A2",
        "3xMut_Reversible", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["pdb_id"] in mut3_pids and r["binding_mode_broad"] == "Reversible_NonCovalent"),
        "3xMut_CovIrr", vals(cx_rows, "bsa_total_twosided_A2", lambda r: r["pdb_id"] in mut3_pids and r["binding_mode_fine"] == "Covalent_Irreversible"),
    )

    # Study/deposition-group BSA aggregation (12 vs 5, incl. unpublished 9Q8D) AND published-paper-only sensitivity (11 vs 5)
    by_paper_rev: dict[str, list[float]] = defaultdict(list)
    by_paper_irr: dict[str, list[float]] = defaultdict(list)
    by_pub_rev: dict[str, list[float]] = defaultdict(list)
    by_pub_irr: dict[str, list[float]] = defaultdict(list)
    raw_pmid_by_pid = {r["pdb_id"]: r["pmid"] for r in summary_rows}
    for r in cx_rows:
        pk = pmid_by_pid[r["pdb_id"]]
        raw_pk = raw_pmid_by_pid[r["pdb_id"]]
        if r["binding_mode_broad"] == "Reversible_NonCovalent":
            by_paper_rev[pk].append(float(r["bsa_total_twosided_A2"]))
            if raw_pk:
                by_pub_rev[raw_pk].append(float(r["bsa_total_twosided_A2"]))
        elif r["binding_mode_fine"] == "Covalent_Irreversible":
            by_paper_irr[pk].append(float(r["bsa_total_twosided_A2"]))
            if raw_pk:
                by_pub_irr[raw_pk].append(float(r["bsa_total_twosided_A2"]))
    add_mwu(
        "BSA_PaperLevel_Rev_vs_CovIrr", "BSA_SizeControl", "study_group_median_bsa_A2",
        "Rev_StudyGroups", np.array([np.median(v) for v in by_paper_rev.values()], dtype=np.float64),
        "CovIrr_StudyGroups", np.array([np.median(v) for v in by_paper_irr.values()], dtype=np.float64),
    )
    add_mwu(
        "BSA_PublishedOnly_Rev_vs_CovIrr", "BSA_SizeControl", "published_paper_median_bsa_A2",
        "Rev_PublishedPapers", np.array([np.median(v) for v in by_pub_rev.values()], dtype=np.float64),
        "CovIrr_PublishedPapers", np.array([np.median(v) for v in by_pub_irr.values()], dtype=np.float64),
    )

    # Spearman(HA, BSA) across all 32 complexes
    ha32 = np.array([float(r["ligand_heavy_atoms"]) for r in cx_rows], dtype=np.float64)
    bsa32 = np.array([float(r["bsa_total_twosided_A2"]) for r in cx_rows], dtype=np.float64)
    rho_ha, p_rho_ha = stats.spearmanr(ha32, bsa32)
    struct_stats.append({
        "test_id": "BSA_Spearman_HA_vs_BSA_All32",
        "test_family": "BSA_SizeControl",
        "metric": "spearman_rho_HA_vs_BSA",
        "group1_label": "All_32_Complexes",
        "group1_n": len(cx_rows),
        "group1_median": fstr(float(np.median(ha32))),
        "group2_label": "BSA_A2",
        "group2_n": len(cx_rows),
        "group2_median": fstr(float(np.median(bsa32))),
        "effect_estimate": fstr(float(rho_ha)),
        "ci95_low": "",
        "ci95_high": "",
        "p_value": fstr(float(p_rho_ha)),
        "bh_fdr_q": "",
    })

    # OLS size-adjusted BSA (BSA ~ 1 + HA + is_rev) for n=31 (Rev vs Irr) and n=32 (Rev vs All Cov)
    for ols_id, sub_rows in [
        ("BSA_OLS_SizeAdjusted_Rev_vs_CovIrr_n31", [r for r in cx_rows if r["binding_mode_fine"] != "Covalent_Reversible_Hemiketal"]),
        ("BSA_OLS_SizeAdjusted_Rev_vs_CovAll_n32", cx_rows),
    ]:
        ha_s = np.array([float(r["ligand_heavy_atoms"]) for r in sub_rows], dtype=np.float64)
        is_rev_s = np.array([1.0 if r["binding_mode_broad"] == "Reversible_NonCovalent" else 0.0 for r in sub_rows], dtype=np.float64)
        bsa_s = np.array([float(r["bsa_total_twosided_A2"]) for r in sub_rows], dtype=np.float64)
        ores = ols_size_adjusted_bsa(ha_s, is_rev_s, bsa_s, n_boot=5000, seed=42)
        struct_stats.append({
            "test_id": ols_id,
            "test_family": "BSA_SizeControl",
            "metric": "ols_beta_rev_given_HA_A2",
            "group1_label": "Reversible_NonCovalent",
            "group1_n": int(np.sum(is_rev_s == 1.0)),
            "group1_median": fstr(ores["beta_ha"]),
            "group2_label": "Covalent_Comparator",
            "group2_n": int(np.sum(is_rev_s == 0.0)),
            "group2_median": fstr(ores["se_rev"]),
            "effect_estimate": fstr(ores["beta_rev"]),
            "ci95_low": fstr(ores["boot_ci_low"]),
            "ci95_high": fstr(ores["boot_ci_high"]),
            "p_value": fstr(ores["ols_p"]),
            "bh_fdr_q": "",
        })

    # Write CSVs
    def write_csv(filename: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with (BASE_DIR / filename).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv("mgll_34pdb_structural_summary.csv", summary_rows)
    write_csv("mgll_ligand_sasa_ablation.csv", sasa_rows)
    write_csv("mgll_lid_residue_motion.csv", motion_rows)
    write_csv("mgll_uniprot_verification_log.csv", verif_rows)
    write_csv("mgll_serine_hydrolase_conservation.csv", cons_rows)
    write_csv("mgll_structural_stats.csv", struct_stats)

    print("\n=== MODULE 1 SUMMARY (34 HUMAN MGLL STRUCTURES) ===")
    print("Oxyanion modes:", {m: sum(1 for r in summary_rows if r["oxyanion_engagement_mode"] == m) for m in sorted({r["oxyanion_engagement_mode"] for r in summary_rows})})
    print("Crystal forms:", {cf: sum(1 for r in summary_rows if r["crystal_form"] == cf) for cf in sorted({r["crystal_form"] for r in summary_rows})})
    print("Water-mediated oxyanion complexes:")
    for r in summary_rows:
        if r["oxyanion_engagement_mode"] == "Water_Mediated_Oxyanion":
            print(
                f"  {r['pdb_id']} ({r['ligand_ccd']}, {r['crystal_form']}): {r['bridging_water_id']} "
                f"occ={float(r['bridging_water_occ']):.2f} B={float(r['bridging_water_bfactor_A2']):.1f} A2 | "
                f"Ala51N={float(r['bridging_water_d_ala51N_A']):.2f} Met123N={float(r['bridging_water_d_met123N_A']):.2f} "
                f"Lig({r['bridging_water_lig_atom']})={float(r['bridging_water_d_lig_acc_A']):.2f} A"
            )
    print("\nSymmetry-mate contacts (<4.5 A):")
    for r in cx_rows:
        if int(r["symmate_polymer_contacts_lt4p5A"]) > 0:
            print(f"  {r['pdb_id']} ({r['ligand_ccd']}): {r['symmate_polymer_contacts_lt4p5A']} contacts, min_d={float(r['symmate_min_dist_A']):.2f} A, sym_delta_BSA={float(r['symmate_delta_bsa_A2']):.1f} A2")

    print("\nKey structural tests:")
    for r in struct_stats:
        q_s = f" q={float(r['bh_fdr_q']):.4g}" if r["bh_fdr_q"] else ""
        print(f"  {r['test_id']:44s} | G1({r['group1_n']})={float(r['group1_median']):.2f} vs G2({r['group2_n']})={float(r['group2_median']):.2f} | eff={float(r['effect_estimate']):+.3f} | p={float(r['p_value']):.4g}{q_s}")

    print("\nCross-family full-length conservation (with 1000-perm null):")
    for r in cons_rows:
        print(
            f"  {r['gene_symbol']:6s}: global={float(r['global_identity_vs_mgll_pct']):.1f}% | "
            f"core={float(r['nonlid_core_identity_vs_mgll_pct']):.1f}% | lid={float(r['lid_region_identity_vs_mgll_pct']):.1f}% "
            f"(Fisher p={float(r['lid_vs_core_fisher_p']):.3f}; null82={float(r['null_perm82_mean_pct']):.1f}% "
            f"[{float(r['null_perm82_ci95_low_pct']):.1f}–{float(r['null_perm82_ci95_high_pct']):.1f}%])"
        )


if __name__ == "__main__":
    main()
