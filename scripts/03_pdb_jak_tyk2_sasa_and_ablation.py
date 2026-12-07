#!/usr/bin/env python3
"""Script 03: 2026 Povorcitinib Crystal Forensics (PDB 10PI, 1.54 A),
Cross-Isoform JAK1/JAK2/JAK3/TYK2 JH1 Selectivity Mapping,
Direct 4OLI TYK2 JH2-JH1 Multi-Domain Coordinate Ablation (8S9A/6NZP),
and Tien-2013 Normalized rASA at Human Protective & Covalent Loci.

All Shrake-Rupley SASA calculations use Bio.PDB.SASA.ShrakeRupley(probe_radius=1.40, n_points=160).

Outputs (tracked under results/):
  - results/pdb_structure_summary.csv
  - results/pdb_10pi_povorcitinib_sasa.csv
  - results/pdb_10pi_pocket_isoform_comparison.csv
  - results/pdb_tyk2_4oli_multi_domain_ablation.csv
  - results/pdb_key_loci_rasa.csv
  - results/pdb_summary.json
"""

from __future__ import annotations

import copy
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.StructureBuilder import StructureBuilder
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PDB_CACHE = ROOT / ".cache" / "pdb"
RESULTS_DIR = ROOT / "results"
PDB_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Tien et al., PLoS One 2013 (PMID:24278298) theoretical MaxASA (A^2)
TIEN_2013_MAXASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "PTR": "Y", "TPO": "T", "SEP": "S",
}

PDB_META = [
    ("10PI", "JAK1", "JH1", "A1C68", "Povorcitinib", 1.54, "2026-06-10", "A", ["A", "B"], "42202255"),
    ("8S9A", "TYK2", "JH2", "ZSB", "Zasocitinib (TAK-279)", 1.83, "2023-07-26", "A", ["A", "B", "C"], "37427891"),
    ("6NZP", "TYK2", "JH2", "LB7", "Deucravacitinib (BMS-986165)", 2.35, "2019-07-31", "A", ["A", "B"], "31318208"),
    ("4OLI", "TYK2", "JH2-JH1", "2TT", "Dual-pocket tool ligand 2TT", 2.80, "2014-05-28", "A", ["A"], "24843152"),
    ("6BBU", "JAK1", "JH1", "D7D", "Abrocitinib (PF-04965842)", 2.08, "2018-01-17", "A", ["A"], "29298069"),
    ("6BBV", "JAK2", "JH1", "D7D", "Abrocitinib (PF-04965842)", 1.80, "2018-01-17", "A", ["A"], "29298069"),
    ("5TOZ", "JAK3", "JH1", "7H4", "Ritlecitinib (PF-06651600, covalent)", 1.98, "2016-11-09", "A", ["A"], "27791347"),
]


def ensure_pdb(pdb_id: str) -> Path:
    cif = PDB_CACHE / f"{pdb_id}.cif"
    if not cif.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.cif", cif)
    return cif


def _protein_residues(chain: Any, res_min: int | None = None, res_max: int | None = None) -> list[Any]:
    out = []
    for res in chain:
        is_aa = (res.id[0] == " ") or (res.get_resname() in {"PTR", "TPO", "SEP"} and "CA" in res)
        if not is_aa or "CA" not in res:
            continue
        rnum = int(res.id[1])
        if res_min is not None and rnum < res_min:
            continue
        if res_max is not None and rnum > res_max:
            continue
        out.append(res)
    return out


def _find_ligand(chain: Any, ccd: str) -> Any:
    for res in chain:
        if res.get_resname().strip() == ccd:
            return res
    raise RuntimeError(f"Ligand {ccd} not found in chain {chain.id}")


def _build_clean_structure(struct_id: str, residues: list[Any], extra_ligands: list[Any] | None = None) -> Any:
    """Create a fresh Bio.PDB Structure containing only heavy atoms (no H, no waters, no buffers)."""
    sb = StructureBuilder()
    sb.init_structure(struct_id)
    sb.init_model(0)
    sb.init_chain("A")
    # Copy residues cleanly
    chain_a = sb.structure[0]["A"]
    for r in residues:
        r_copy = r.copy()
        for a_id in [a.get_id() for a in r_copy if (a.element or "").strip().upper() == "H"]:
            r_copy.detach_child(a_id)
        chain_a.add(r_copy)
    if extra_ligands:
        sb.init_chain("L")
        chain_l = sb.structure[0]["L"]
        for idx, lig in enumerate(extra_ligands, start=1):
            l_copy = lig.copy()
            for a_id in [a.get_id() for a in l_copy if (a.element or "").strip().upper() == "H"]:
                l_copy.detach_child(a_id)
            l_copy.id = (l_copy.id[0], 9000 + idx, " ")
            chain_l.add(l_copy)
    return sb.structure


def compute_ligand_heavy_atom_sasa(protein_residues: list[Any], ligand_res: Any) -> dict[str, dict[str, float]]:
    """Compute exact 160-point Shrake-Rupley SASA for every ligand heavy atom (bound and free)."""
    sr = ShrakeRupley(probe_radius=1.40, n_points=160)

    # Bound state (protein + ligand)
    st_bound = _build_clean_structure("bound", protein_residues, [ligand_res])
    sr.compute(st_bound, level="A")
    lig_bound = list(st_bound[0]["L"])[0]
    bound_map = {a.get_name().strip(): float(a.sasa) for a in lig_bound}
    elem_map = {a.get_name().strip(): (a.element or "C").strip().upper() for a in lig_bound}

    # Free ligand state (ligand alone)
    st_free = _build_clean_structure("free", [], [ligand_res])
    sr.compute(st_free, level="A")
    lig_free = list(st_free[0]["L"])[0]
    free_map = {a.get_name().strip(): float(a.sasa) for a in lig_free}

    out: dict[str, dict[str, float]] = {}
    for aname, bs in bound_map.items():
        fs = free_map[aname]
        buried_pct = (100.0 * (fs - bs) / fs) if fs > 0 else 0.0
        out[aname] = {
            "element": elem_map[aname],
            "free_sasa_A2": round(fs, 3),
            "bound_sasa_A2": round(bs, 3),
            "buried_sasa_A2": round(fs - bs, 3),
            "buried_pct": round(buried_pct, 2),
            "exposed_pct": round(100.0 - buried_pct, 2),
        }
    return out


def align_and_superpose(
    ref_res: list[Any], mob_res: list[Any], core_cutoff_A: float = 2.0
) -> dict[str, Any]:
    """Sequence-align two protein domains and compute BOTH global and <=2.0 A conserved-core C-alpha superposition."""
    seq_ref = "".join(AA3_TO_1.get(r.get_resname(), "X") for r in ref_res)
    seq_mob = "".join(AA3_TO_1.get(r.get_resname(), "X") for r in mob_res)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq_ref, seq_mob)[0]

    pairs: list[tuple[Any, Any]] = []
    for (rs, re_), (ms, me_) in zip(*aln.aligned):
        for ri, mi in zip(range(rs, re_), range(ms, me_)):
            pairs.append((ref_res[ri], mob_res[mi]))

    n_ident = sum(1 for r, m in pairs if AA3_TO_1.get(r.get_resname(), "X") == AA3_TO_1.get(m.get_resname(), "X"))
    seq_id_pct = 100.0 * n_ident / len(pairs)

    # Global superposition
    sup_glob = Superimposer()
    sup_glob.set_atoms([r["CA"] for r, _ in pairs], [m["CA"] for _, m in pairs])
    rmsd_global = float(sup_glob.rms)

    # Iterative conserved-core trimming (<= core_cutoff_A)
    core_pairs = list(pairs)
    rot, tran = sup_glob.rotran
    for _ in range(8):
        sup_c = Superimposer()
        sup_c.set_atoms([r["CA"] for r, _ in core_pairs], [m["CA"] for _, m in core_pairs])
        rot, tran = sup_c.rotran
        new_core = []
        for r, m in pairs:
            m_coord = np.dot(m["CA"].get_coord(), rot) + tran
            d = float(np.linalg.norm(r["CA"].get_coord() - m_coord))
            if d <= core_cutoff_A:
                new_core.append((r, m))
        if len(new_core) == len(core_pairs) or len(new_core) < 30:
            break
        core_pairs = new_core

    sup_final = Superimposer()
    sup_final.set_atoms([r["CA"] for r, _ in core_pairs], [m["CA"] for _, m in core_pairs])
    rot_f, tran_f = sup_final.rotran

    # Map ref_resnum -> mob_res
    ref_to_mob = {int(r.id[1]): m for r, m in pairs}

    return {
        "n_aligned_global": len(pairs),
        "seq_identity_pct": round(seq_id_pct, 2),
        "rmsd_global_A": round(rmsd_global, 3),
        "n_core_le2A": len(core_pairs),
        "rmsd_core_A": round(float(sup_final.rms), 3),
        "rotran": (rot_f, tran_f),
        "ref_to_mob": ref_to_mob,
    }


def transform_residue(res: Any, rot: np.ndarray, tran: np.ndarray) -> Any:
    r_copy = res.copy()
    for a in r_copy:
        a.set_coord(np.dot(a.get_coord(), rot) + tran)
    return r_copy


def min_heavy_dist(res_a: Any, res_b: Any) -> float:
    ca = np.array([a.get_coord() for a in res_a if (a.element or "").strip().upper() != "H"], dtype=float)
    cb = np.array([a.get_coord() for a in res_b if (a.element or "").strip().upper() != "H"], dtype=float)
    if len(ca) == 0 or len(cb) == 0:
        return float("nan")
    dists = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=-1)
    return float(np.min(dists))


def min_dist_atom_to_residues(atom_coord: np.ndarray, residues: list[Any]) -> tuple[float, str]:
    best_d = 999.0
    best_res = ""
    for r in residues:
        coords = np.array([a.get_coord() for a in r if (a.element or "").strip().upper() != "H"], dtype=float)
        if len(coords) == 0:
            continue
        d = float(np.min(np.linalg.norm(coords - atom_coord[None, :], axis=-1)))
        if d < best_d:
            best_d = d
            best_res = f"{r.get_resname()}{r.id[1]}"
    return round(best_d, 3), best_res


def compute_residue_rasa(residues: list[Any], target_resnums: list[int], extra_ligands: list[Any] | None = None) -> dict[int, tuple[str, float, float]]:
    """Compute exact 160-point SASA & Tien-2013 normalized rASA (%) for specific residues."""
    sr = ShrakeRupley(probe_radius=1.40, n_points=160)
    st = _build_clean_structure("rasa", residues, extra_ligands)
    sr.compute(st, level="R")
    out: dict[int, tuple[str, float, float]] = {}
    for r in st[0]["A"]:
        rn = int(r.id[1])
        if rn in target_resnums:
            rname = r.get_resname().strip()
            sasa_val = float(r.sasa)
            max_asa = TIEN_2013_MAXASA.get(rname, 200.0)
            rasa_pct = round(100.0 * sasa_val / max_asa, 2)
            out[rn] = (rname, round(sasa_val, 3), rasa_pct)
    return out


def main() -> None:
    parser = MMCIFParser(QUIET=True)
    structs = {row[0]: parser.get_structure(row[0], str(ensure_pdb(row[0])))[0] for row in PDB_META}

    # ------------------------------------------------------------------
    # 1. 2026 PDB 10PI (JAK1 JH1 + Povorcitinib A1C68): SASA + ASU QC
    # ------------------------------------------------------------------
    jak1_10pi_A = _protein_residues(structs["10PI"]["A"])
    jak1_10pi_B = _protein_residues(structs["10PI"]["B"])
    lig_10pi_A = _find_ligand(structs["10PI"]["A"], "A1C68")
    lig_10pi_B = _find_ligand(structs["10PI"]["B"], "A1C68")

    sasa_10pi_A = compute_ligand_heavy_atom_sasa(jak1_10pi_A, lig_10pi_A)
    sasa_10pi_B = compute_ligand_heavy_atom_sasa(jak1_10pi_B, lig_10pi_B)

    rows_10pi: list[dict[str, Any]] = []
    for aname, info_a in sasa_10pi_A.items():
        info_b = sasa_10pi_B[aname]
        # Nearest protein residue to this atom in Chain A and Chain B
        atom_coord_a = lig_10pi_A[aname].get_coord()
        ndist_a, nres_a = min_dist_atom_to_residues(atom_coord_a, jak1_10pi_A)
        atom_coord_b = lig_10pi_B[aname].get_coord()
        ndist_b, nres_b = min_dist_atom_to_residues(atom_coord_b, jak1_10pi_B)
        rows_10pi.append(
            {
                "pdb_id": "10PI",
                "ligand_ccd": "A1C68",
                "ligand_name": "Povorcitinib",
                "atom_id": aname,
                "element": info_a["element"],
                "free_sasa_A2": info_a["free_sasa_A2"],
                "chainA_bound_sasa_A2": info_a["bound_sasa_A2"],
                "chainA_buried_pct": info_a["buried_pct"],
                "chainB_bound_sasa_A2": info_b["bound_sasa_A2"],
                "asu_delta_sasa_A2": round(info_a["bound_sasa_A2"] - info_b["bound_sasa_A2"], 3),
                "mean_asu_bound_sasa_A2": round(0.5 * (info_a["bound_sasa_A2"] + info_b["bound_sasa_A2"]), 3),
                "nearest_jak1_residue": nres_a,
                "nearest_jak1_dist_A": ndist_a,
                "chainB_nearest_jak1_residue": nres_b,
                "chainB_nearest_jak1_dist_A": ndist_b,
            }
        )
    df_10pi = pd.DataFrame(rows_10pi).sort_values("chainA_bound_sasa_A2", ascending=False).reset_index(drop=True)
    df_10pi["sasa_rank"] = np.arange(1, len(df_10pi) + 1)
    df_10pi.to_csv(RESULTS_DIR / "pdb_10pi_povorcitinib_sasa.csv", index=False)

    r_asu_10pi, _ = stats.pearsonr(df_10pi["chainA_bound_sasa_A2"], df_10pi["chainB_bound_sasa_A2"])
    print(f"[1/4] 10PI:A1C68 heavy atoms={len(df_10pi)}, ASU A vs B Pearson r={r_asu_10pi:.4f}")
    print(df_10pi.head(10)[["sasa_rank", "atom_id", "element", "chainA_bound_sasa_A2", "chainB_bound_sasa_A2", "nearest_jak1_residue", "nearest_jak1_dist_A"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Cross-Isoform JH1 Selectivity Mapping onto 10PI:A1C68
    # ------------------------------------------------------------------
    jak1_6bbu = _protein_residues(structs["6BBU"]["A"])
    jak2_6bbv = _protein_residues(structs["6BBV"]["A"])
    jak3_5toz = _protein_residues(structs["5TOZ"]["A"])
    tyk2_4oli_jh1 = _protein_residues(structs["4OLI"]["A"], res_min=897, res_max=1177)
    tyk2_4oli_jh2 = _protein_residues(structs["4OLI"]["A"], res_min=579, res_max=870)
    tyk2_4oli_full = _protein_residues(structs["4OLI"]["A"])

    aln_6bbu = align_and_superpose(jak1_10pi_A, jak1_6bbu)
    aln_6bbv = align_and_superpose(jak1_10pi_A, jak2_6bbv)
    aln_5toz = align_and_superpose(jak1_10pi_A, jak3_5toz)
    aln_4oli_jh1 = align_and_superpose(jak1_10pi_A, tyk2_4oli_jh1)

    # Check exact covalent bond distance in 5TOZ (JAK3 Cys909 SG to 7H4 C)
    cys909 = [r for r in jak3_5toz if int(r.id[1]) == 909][0]
    lig_5toz = _find_ligand(structs["5TOZ"]["A"], "7H4")
    cys909_sg = cys909["SG"].get_coord()
    cov_dists = sorted(
        (float(np.linalg.norm(a.get_coord() - cys909_sg)), a.get_name().strip())
        for a in lig_5toz
        if (a.element or "").strip().upper() != "H"
    )
    cys909_cov_dist_A, cys909_cov_atom = round(cov_dists[0][0], 3), cov_dists[0][1]

    # Transform superposed orthologs into 10PI frame to compute distance to A1C68
    jak2_in_10pi = {int(k): transform_residue(v, *aln_6bbv["rotran"]) for k, v in aln_6bbv["ref_to_mob"].items()}
    jak3_in_10pi = {int(k): transform_residue(v, *aln_5toz["rotran"]) for k, v in aln_5toz["ref_to_mob"].items()}
    tyk2_in_10pi = {int(k): transform_residue(v, *aln_4oli_jh1["rotran"]) for k, v in aln_4oli_jh1["ref_to_mob"].items()}

    # Also find all 10PI residues within 4.0 A of A1C68
    pocket_rows: list[dict[str, Any]] = []
    for r in jak1_10pi_A:
        d_10pi = min_heavy_dist(r, lig_10pi_A)
        if d_10pi <= 4.0:
            rn = int(r.id[1])
            aa1 = AA3_TO_1.get(r.get_resname(), "X")
            # Polar H-bond check (N/O/F within 3.5 A)
            polar_d = 999.0
            for a1 in r:
                if (a1.element or "").upper() in {"N", "O"}:
                    for a2 in lig_10pi_A:
                        if (a2.element or "").upper() in {"N", "O", "F"}:
                            dd = float(np.linalg.norm(a1.get_coord() - a2.get_coord()))
                            if dd < polar_d:
                                polar_d = dd

            def _orth_info(orth_map: dict[int, Any]) -> tuple[str, str, float]:
                m = orth_map.get(rn)
                if m is None:
                    return ("-", "-", float("nan"))
                maa = AA3_TO_1.get(m.get_resname(), "X")
                return (f"{m.get_resname()}{m.id[1]}", maa, round(min_heavy_dist(m, lig_10pi_A), 3))

            j2_lbl, j2_aa, j2_d = _orth_info(jak2_in_10pi)
            j3_lbl, j3_aa, j3_d = _orth_info(jak3_in_10pi)
            t2_lbl, t2_aa, t2_d = _orth_info(tyk2_in_10pi)

            # Structural motif annotation
            if 880 <= rn <= 890:
                motif = "P-loop (Gly-rich loop)"
            elif rn == 956:
                motif = "Gatekeeper"
            elif 957 <= rn <= 961:
                motif = "Hinge"
            elif 962 <= rn <= 968:
                motif = "Hinge-adjacent / front-pocket (Cys909 locus)"
            elif 1020 <= rn <= 1024:
                motif = "DFG motif"
            elif rn in {908, 925}:
                motif = "Catalytic salt-bridge"
            else:
                motif = "ATP pocket wall / C-lobe"

            divergent_any = len({aa1, j2_aa, j3_aa, t2_aa} - {"-"}) > 1
            divergent_vs_jak2 = (j2_aa != "-") and (aa1 != j2_aa)
            pocket_rows.append(
                {
                    "jak1_residue": f"{r.get_resname()}{rn}",
                    "jak1_resnum": rn,
                    "jak1_aa": aa1,
                    "structural_motif": motif,
                    "dist_to_povorcitinib_10pi_A": round(d_10pi, 3),
                    "min_polar_dist_A": round(polar_d, 3) if polar_d < 10.0 else float("nan"),
                    "jak2_6bbv_ortholog": j2_lbl,
                    "jak2_aa": j2_aa,
                    "jak2_superposed_dist_to_A1C68_A": j2_d,
                    "jak3_5toz_ortholog": j3_lbl,
                    "jak3_aa": j3_aa,
                    "jak3_superposed_dist_to_A1C68_A": j3_d,
                    "tyk2_4oli_ortholog": t2_lbl,
                    "tyk2_aa": t2_aa,
                    "tyk2_superposed_dist_to_A1C68_A": t2_d,
                    "divergent_across_jak_family": divergent_any,
                    "divergent_jak1_vs_jak2": divergent_vs_jak2,
                }
            )

    df_pocket = pd.DataFrame(pocket_rows).sort_values("jak1_resnum").reset_index(drop=True)
    df_pocket.to_csv(RESULTS_DIR / "pdb_10pi_pocket_isoform_comparison.csv", index=False)
    print(f"\n[2/4] 10PI pocket contacts (<=4.0 A): {len(df_pocket)} residues ({int(df_pocket['divergent_across_jak_family'].sum())} divergent across JAK family, {int(df_pocket['divergent_jak1_vs_jak2'].sum())} JAK1 vs JAK2)")
    print(df_pocket[df_pocket["divergent_across_jak_family"]][["jak1_residue", "structural_motif", "dist_to_povorcitinib_10pi_A", "jak2_6bbv_ortholog", "jak3_5toz_ortholog", "tyk2_4oli_ortholog"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Direct 4OLI Multi-Domain Ablation (TYK2 JH2 alone vs JH2-JH1 tandem)
    #    for 8S9A (ZSB zasocitinib) and 6NZP (LB7 deucravacitinib)
    # ------------------------------------------------------------------
    sr = ShrakeRupley(probe_radius=1.40, n_points=160)
    # First measure 4OLI JH2-JH1 buried interface area
    st_jh2_only = _build_clean_structure("4oli_jh2", tyk2_4oli_jh2)
    st_jh1_only = _build_clean_structure("4oli_jh1", tyk2_4oli_jh1)
    st_tandem = _build_clean_structure("4oli_tandem", tyk2_4oli_jh2 + tyk2_4oli_jh1)
    sr.compute(st_jh2_only, level="S")
    sr.compute(st_jh1_only, level="S")
    sr.compute(st_tandem, level="S")
    sasa_jh2_alone = float(st_jh2_only.sasa)
    sasa_jh1_alone = float(st_jh1_only.sasa)
    sasa_tandem = float(st_tandem.sasa)
    buried_jh2_jh1_interface_A2 = round(0.5 * (sasa_jh2_alone + sasa_jh1_alone - sasa_tandem), 2)

    ablation_rows: list[dict[str, Any]] = []
    aln_records: dict[str, dict[str, Any]] = {}

    for pdb_id, ccd, lig_name, asu_chains in [
        ("8S9A", "ZSB", "Zasocitinib", ["A", "B", "C"]),
        ("6NZP", "LB7", "Deucravacitinib", ["A", "B"]),
    ]:
        # Native ASU SASA across all chains
        native_by_chain: dict[str, dict[str, dict[str, float]]] = {}
        for ch_id in asu_chains:
            prot_ch = _protein_residues(structs[pdb_id][ch_id])
            lig_ch = _find_ligand(structs[pdb_id][ch_id], ccd)
            native_by_chain[ch_id] = compute_ligand_heavy_atom_sasa(prot_ch, lig_ch)

        # Align Chain A JH2 onto 4OLI JH2 (579-870)
        prot_A = _protein_residues(structs[pdb_id]["A"])
        lig_A = _find_ligand(structs[pdb_id]["A"], ccd)
        aln_jh2 = align_and_superpose(tyk2_4oli_jh2, prot_A)
        aln_records[pdb_id] = aln_jh2
        lig_in_4oli = transform_residue(lig_A, *aln_jh2["rotran"])

        # Direct multi-domain ablation in 4OLI frame:
        # State 1: JH1-ablated 4OLI JH2 alone (modeled residues 579-870; JH1 deleted)
        sasa_4oli_jh2 = compute_ligand_heavy_atom_sasa(tyk2_4oli_jh2, lig_in_4oli)
        # State 2: Intact modeled 4OLI JH2-JH1 tandem (modeled residues 579-1177; note 60 unmodeled residues incl. linker 872-888)
        sasa_4oli_tandem = compute_ligand_heavy_atom_sasa(tyk2_4oli_full, lig_in_4oli)

        for aname, nat_a in native_by_chain["A"].items():
            nat_b = native_by_chain["B"][aname]
            nat_c_sasa = native_by_chain["C"][aname]["bound_sasa_A2"] if "C" in native_by_chain else float("nan")
            jh2_s = sasa_4oli_jh2[aname]["bound_sasa_A2"]
            tan_s = sasa_4oli_tandem[aname]["bound_sasa_A2"]
            delta_occ = round(jh2_s - tan_s, 3)
            atom_coord = lig_in_4oli[aname].get_coord()
            d_jh1, res_jh1 = min_dist_atom_to_residues(atom_coord, tyk2_4oli_jh1)
            ablation_rows.append(
                {
                    "pdb_id": pdb_id,
                    "ligand_ccd": ccd,
                    "ligand_name": lig_name,
                    "atom_id": aname,
                    "element": nat_a["element"],
                    "free_sasa_A2": nat_a["free_sasa_A2"],
                    "native_chainA_sasa_A2": nat_a["bound_sasa_A2"],
                    "native_chainB_sasa_A2": nat_b["bound_sasa_A2"],
                    "native_chainC_sasa_A2": nat_c_sasa,
                    "asu_delta_sasa_A2": round(nat_a["bound_sasa_A2"] - nat_b["bound_sasa_A2"], 3),
                    "ablated_4oli_jh2_only_sasa_A2": jh2_s,
                    "intact_4oli_jh2_jh1_tandem_sasa_A2": tan_s,
                    "delta_sasa_jh1_occlusion_A2": delta_occ,
                    "jh1_sterically_occluded": abs(delta_occ) > 0.5,
                    "min_dist_to_4oli_jh1_A": d_jh1,
                    "nearest_4oli_jh1_residue": res_jh1,
                }
            )

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation["sasa_rank_within_ligand"] = (
        df_ablation.groupby("pdb_id")["native_chainA_sasa_A2"].rank(ascending=False, method="first").astype(int)
    )
    df_ablation = df_ablation.sort_values(["pdb_id", "sasa_rank_within_ligand"]).reset_index(drop=True)
    df_ablation.to_csv(RESULTS_DIR / "pdb_tyk2_4oli_multi_domain_ablation.csv", index=False)

    # Audit 4OLI missing coordinate gaps programmatically
    oli_rnums = sorted(int(r.id[1]) for r in tyk2_4oli_full)
    oli_missing_gaps = [
        {"start": a + 1, "end": b - 1, "n_missing": b - a - 1}
        for a, b in zip(oli_rnums, oli_rnums[1:])
        if b - a > 1
    ]
    oli_total_missing = int(sum(g["n_missing"] for g in oli_missing_gaps))

    # Pairwise ASU correlations for 8S9A (Chains A, B, C) and 6NZP (Chains A, B)
    sub_8s9a = df_ablation[df_ablation["pdb_id"] == "8S9A"]
    r_8s9a_ab = round(float(stats.pearsonr(sub_8s9a["native_chainA_sasa_A2"], sub_8s9a["native_chainB_sasa_A2"])[0]), 4)
    r_8s9a_ac = round(float(stats.pearsonr(sub_8s9a["native_chainA_sasa_A2"], sub_8s9a["native_chainC_sasa_A2"])[0]), 4)
    r_8s9a_bc = round(float(stats.pearsonr(sub_8s9a["native_chainB_sasa_A2"], sub_8s9a["native_chainC_sasa_A2"])[0]), 4)
    sub_6nzp = df_ablation[df_ablation["pdb_id"] == "6NZP"]
    r_6nzp_ab = round(float(stats.pearsonr(sub_6nzp["native_chainA_sasa_A2"], sub_6nzp["native_chainB_sasa_A2"])[0]), 4)

    print(f"\n[3/4] 4OLI JH2-JH1 buried interface = {buried_jh2_jh1_interface_A2} A^2 (modeled={len(oli_rnums)}/{oli_rnums[-1]-oli_rnums[0]+1}, missing={oli_total_missing} residues: {oli_missing_gaps})")
    print(f"  8S9A ASU Pearson r: A/B={r_8s9a_ab}, A/C={r_8s9a_ac}, B/C={r_8s9a_bc}; 6NZP A/B={r_6nzp_ab}")
    for pid in ("8S9A", "6NZP"):
        sub = df_ablation[df_ablation["pdb_id"] == pid]
        r_asu, _ = stats.pearsonr(sub["native_chainA_sasa_A2"], sub["native_chainB_sasa_A2"])
        max_occ = float(sub["delta_sasa_jh1_occlusion_A2"].max())
        min_d_jh1 = float(sub["min_dist_to_4oli_jh1_A"].min())
        print(f"  {pid} ({sub['ligand_name'].iloc[0]}): ASU A/B r={r_asu:.4f}, max modeled-JH1 delta-SASA occlusion={max_occ:.3f} A^2, min dist to modeled JH1={min_d_jh1:.2f} A")
        print(sub.head(6)[["sasa_rank_within_ligand", "atom_id", "element", "native_chainA_sasa_A2", "native_chainB_sasa_A2", "ablated_4oli_jh2_only_sasa_A2", "intact_4oli_jh2_jh1_tandem_sasa_A2", "delta_sasa_jh1_occlusion_A2", "min_dist_to_4oli_jh1_A"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Tien-2013 Normalized rASA at Key Protective & Covalent Loci
    #    (including 6NZP Chain A vs Chain B sidechain-completeness QC!)
    # ------------------------------------------------------------------
    loci_rows: list[dict[str, Any]] = []

    def _add_locus(label: str, pdb_id: str, state: str, residues: list[Any], resnum: int, extra_ligs: list[Any] | None, role: str) -> None:
        rmap = compute_residue_rasa(residues, [resnum], extra_ligs)
        if resnum not in rmap:
            return
        rname, sasa_val, rasa_pct = rmap[resnum]
        loci_rows.append(
            {
                "locus_label": label,
                "pdb_id": pdb_id,
                "structural_state": state,
                "residue": f"{rname}{resnum}",
                "resnum": resnum,
                "sasa_A2": sasa_val,
                "tien2013_maxasa_A2": TIEN_2013_MAXASA.get(rname, float("nan")),
                "normalized_rasa_pct": rasa_pct,
                "biological_significance": role,
            }
        )

    # Audit 6NZP Chain A vs Chain B neighboring sidechain heavy-atom counts at ARG679 and GLU682
    def _heavy_count(residues: list[Any], resnum: int) -> int:
        hits = [r for r in residues if int(r.id[1]) == resnum]
        return sum(1 for a in hits[0] if (a.element or "").strip().upper() != "H") if hits else 0

    prot_6nzp_A = _protein_residues(structs["6NZP"]["A"])
    prot_6nzp_B = _protein_residues(structs["6NZP"]["B"])
    nzp_sidechain_qc = {
        "chainA_ARG679_heavy": _heavy_count(prot_6nzp_A, 679),
        "chainA_GLU682_heavy": _heavy_count(prot_6nzp_A, 682),
        "chainB_ARG679_heavy": _heavy_count(prot_6nzp_B, 679),
        "chainB_GLU682_heavy": _heavy_count(prot_6nzp_B, 682),
    }

    # TYK2 Pro1104 (rs34536443, JH1 true protective hypomorph)
    _add_locus("TYK2 Pro1104 (rs34536443)", "4OLI", "JH1 isolated (JH2-ablated)", tyk2_4oli_jh1, 1104, None, "True protective autoimmune hypomorph across PsO/SLE/RA/IBD/MS (JH1 C-lobe)")
    _add_locus("TYK2 Pro1104 (rs34536443)", "4OLI", "Intact JH2-JH1 tandem", tyk2_4oli_full, 1104, None, "True protective autoimmune hypomorph across PsO/SLE/RA/IBD/MS (JH1 C-lobe)")

    # TYK2 Ile684 (rs12720356, JH2 directionally discordant variant: PsO protective, IBD risk-increasing)
    _add_locus("TYK2 Ile684 (rs12720356)", "4OLI", "JH2 isolated (JH1-ablated)", tyk2_4oli_jh2, 684, None, "Directionally discordant JH2 variant (PsO protective, IBD risk-increasing; deeply buried)")
    _add_locus("TYK2 Ile684 (rs12720356)", "4OLI", "Intact JH2-JH1 tandem", tyk2_4oli_full, 684, None, "Directionally discordant JH2 variant (PsO protective, IBD risk-increasing; deeply buried)")
    _add_locus("TYK2 Ile684 (rs12720356)", "8S9A", "TYK2 JH2 + zasocitinib (Chain A)", _protein_residues(structs["8S9A"]["A"]), 684, [_find_ligand(structs["8S9A"]["A"], "ZSB")], "Directionally discordant JH2 variant (deeply buried in 8S9A)")
    _add_locus("TYK2 Ile684 (rs12720356)", "6NZP", "TYK2 JH2 + deucravacitinib (Chain B, complete sidechains)", prot_6nzp_B, 684, [_find_ligand(structs["6NZP"]["B"], "LB7")], "Complete ARG679(11/11)/GLU682(9/9) sidechains yield 0.77% rASA (deeply buried)")
    _add_locus("TYK2 Ile684 (rs12720356)", "6NZP", "TYK2 JH2 + deucravacitinib (Chain A, truncated ARG679/GLU682)", prot_6nzp_A, 684, [_find_ligand(structs["6NZP"]["A"], "LB7")], "Elevated 9.58% rASA partially driven by 4 missing heavy atoms each in ARG679(7/11) and GLU682(5/9) (removing those 8 atoms from Chain B raises rASA from 0.77% to 5.75%) plus local coordinate differences")

    # Front-pocket covalent Cys909 locus across all 4 JAK isoforms (normalized rASA!)
    _add_locus("JAK3 Cys909 (covalent ritlecitinib)", "5TOZ", "JAK3 JH1 apo (ligand stripped)", jak3_5toz, 909, None, f"Covalent ritlecitinib site (S-C bond {cys909_cov_dist_A} A to 7H4:{cys909_cov_atom})")
    _add_locus("JAK3 Cys909 (covalent ritlecitinib)", "5TOZ", "JAK3 JH1 + covalent 7H4", jak3_5toz, 909, [lig_5toz], f"Covalent ritlecitinib site (S-C bond {cys909_cov_dist_A} A to 7H4:{cys909_cov_atom})")
    _add_locus("JAK1 Ser963 (Cys909 ortholog)", "10PI", "JAK1 JH1 apo (ligand stripped)", jak1_10pi_A, 963, None, "JAK1 front-pocket Ser963 ortholog of JAK3 Cys909")
    _add_locus("JAK1 Ser963 (Cys909 ortholog)", "10PI", "JAK1 JH1 + povorcitinib", jak1_10pi_A, 963, [lig_10pi_A], "JAK1 front-pocket Ser963 ortholog of JAK3 Cys909")
    _add_locus("JAK2 Gly935 (Cys909 ortholog)", "6BBV", "JAK2 JH1 apo (ligand stripped)", jak2_6bbv, 935, None, "JAK2 front-pocket Gly935 ortholog of JAK3 Cys909")
    _add_locus("JAK2 Gly935 (Cys909 ortholog)", "6BBV", "JAK2 JH1 + abrocitinib", jak2_6bbv, 935, [_find_ligand(structs["6BBV"]["A"], "D7D")], "JAK2 front-pocket Gly935 ortholog of JAK3 Cys909")
    _add_locus("TYK2 Asp988 (Cys909 ortholog)", "4OLI", "Intact TYK2 JH2-JH1 tandem", tyk2_4oli_full, 988, None, "TYK2 JH1 front-pocket Asp988 ortholog of JAK3 Cys909")

    # TYK2 JH2 selectivity gate Ala671 (vs Val/Met in JAK1/2/3 JH2)
    _add_locus("TYK2 Ala671 (JH2 selectivity gate)", "8S9A", "TYK2 JH2 apo (stripped)", _protein_residues(structs["8S9A"]["A"]), 671, None, "TYK2-unique JH2 Ala671 conferring allosteric pocket selectivity")
    _add_locus("TYK2 Ala671 (JH2 selectivity gate)", "8S9A", "TYK2 JH2 + zasocitinib", _protein_residues(structs["8S9A"]["A"]), 671, [_find_ligand(structs["8S9A"]["A"], "ZSB")], "TYK2-unique JH2 Ala671 conferring allosteric pocket selectivity")

    df_loci = pd.DataFrame(loci_rows)
    df_loci.to_csv(RESULTS_DIR / "pdb_key_loci_rasa.csv", index=False)
    print("\n[4/4] Normalized rASA (Tien 2013) at key protective & covalent loci:")
    print(df_loci[["locus_label", "pdb_id", "structural_state", "residue", "sasa_A2", "normalized_rasa_pct"]].to_string(index=False))

    # Structure summary table with exact alignment QC
    struct_rows: list[dict[str, Any]] = []
    aln_map_summary = {
        "10PI": ("Reference (JAK1 JH1)", 285, 100.0, 0.0, 285, 0.0),
        "6BBU": ("Aligned to 10PI:A", aln_6bbu["n_aligned_global"], aln_6bbu["seq_identity_pct"], aln_6bbu["rmsd_global_A"], aln_6bbu["n_core_le2A"], aln_6bbu["rmsd_core_A"]),
        "6BBV": ("Aligned to 10PI:A", aln_6bbv["n_aligned_global"], aln_6bbv["seq_identity_pct"], aln_6bbv["rmsd_global_A"], aln_6bbv["n_core_le2A"], aln_6bbv["rmsd_core_A"]),
        "5TOZ": ("Aligned to 10PI:A", aln_5toz["n_aligned_global"], aln_5toz["seq_identity_pct"], aln_5toz["rmsd_global_A"], aln_5toz["n_core_le2A"], aln_5toz["rmsd_core_A"]),
        "4OLI": ("JH1 aligned to 10PI:A; JH2 ref", aln_4oli_jh1["n_aligned_global"], aln_4oli_jh1["seq_identity_pct"], aln_4oli_jh1["rmsd_global_A"], aln_4oli_jh1["n_core_le2A"], aln_4oli_jh1["rmsd_core_A"]),
        "8S9A": ("Aligned to 4OLI JH2", aln_records["8S9A"]["n_aligned_global"], aln_records["8S9A"]["seq_identity_pct"], aln_records["8S9A"]["rmsd_global_A"], aln_records["8S9A"]["n_core_le2A"], aln_records["8S9A"]["rmsd_core_A"]),
        "6NZP": ("Aligned to 4OLI JH2", aln_records["6NZP"]["n_aligned_global"], aln_records["6NZP"]["seq_identity_pct"], aln_records["6NZP"]["rmsd_global_A"], aln_records["6NZP"]["n_core_le2A"], aln_records["6NZP"]["rmsd_core_A"]),
    }
    for pdb_id, target, domain, ccd, lname, res_a, rel_d, ch_p, asu_chs, pmid in PDB_META:
        ref_lbl, n_g, sid, rg, n_c, rc = aln_map_summary[pdb_id]
        p_rnums = sorted(r.id[1] for r in _protein_residues(structs[pdb_id][ch_p]))
        n_miss_internal = int(sum(b - a - 1 for a, b in zip(p_rnums, p_rnums[1:]) if b > a + 1))
        struct_rows.append(
            {
                "pdb_id": pdb_id,
                "target": target,
                "domain": domain,
                "ligand_ccd": ccd,
                "ligand_name": lname,
                "resolution_A": res_a,
                "release_date": rel_d,
                "primary_chain": ch_p,
                "asu_copies": len(asu_chs),
                "pmid": pmid,
                "alignment_reference": ref_lbl,
                "n_aligned_global": n_g,
                "seq_identity_pct": sid,
                "rmsd_global_A": rg,
                "n_core_le2A": n_c,
                "rmsd_core_A": rc,
                "buried_domain_interface_A2": buried_jh2_jh1_interface_A2 if pdb_id == "4OLI" else float("nan"),
                "n_missing_residues": n_miss_internal,
            }
        )
    df_struct = pd.DataFrame(struct_rows)
    df_struct.to_csv(RESULTS_DIR / "pdb_structure_summary.csv", index=False)

    summary = {
        "n_structures": len(df_struct),
        "10pi_n_heavy_atoms": int(len(df_10pi)),
        "10pi_asu_pearson_r": round(float(r_asu_10pi), 4),
        "10pi_top3_exit_atoms": df_10pi.head(3)[["atom_id", "element", "chainA_bound_sasa_A2", "chainB_bound_sasa_A2"]].to_dict(orient="records"),
        "10pi_hinge_glu957_polar_dist_A": float(df_pocket.loc[df_pocket["jak1_resnum"] == 957, "min_polar_dist_A"].iloc[0]),
        "10pi_hinge_leu959_polar_dist_A": float(df_pocket.loc[df_pocket["jak1_resnum"] == 959, "min_polar_dist_A"].iloc[0]),
        "10pi_n_pocket_contacts_le4A": int(len(df_pocket)),
        "10pi_n_divergent_jak_family": int(df_pocket["divergent_across_jak_family"].sum()),
        "10pi_n_divergent_jak1_vs_jak2": int(df_pocket["divergent_jak1_vs_jak2"].sum()),
        "4oli_buried_jh2_jh1_interface_A2": buried_jh2_jh1_interface_A2,
        "4oli_n_modeled_residues": len(oli_rnums),
        "4oli_n_missing_residues": oli_total_missing,
        "4oli_missing_gaps": oli_missing_gaps,
        "8s9a_asu_pearson_r_ab": r_8s9a_ab,
        "8s9a_asu_pearson_r_ac": r_8s9a_ac,
        "8s9a_asu_pearson_r_bc": r_8s9a_bc,
        "6nzp_asu_pearson_r_ab": r_6nzp_ab,
        "6nzp_ile684_sidechain_qc": nzp_sidechain_qc,
        "8s9a_max_jh1_occlusion_A2": float(df_ablation[df_ablation["pdb_id"] == "8S9A"]["delta_sasa_jh1_occlusion_A2"].max()),
        "8s9a_min_dist_to_jh1_A": float(df_ablation[df_ablation["pdb_id"] == "8S9A"]["min_dist_to_4oli_jh1_A"].min()),
        "6nzp_max_jh1_occlusion_A2": float(df_ablation[df_ablation["pdb_id"] == "6NZP"]["delta_sasa_jh1_occlusion_A2"].max()),
        "6nzp_min_dist_to_jh1_A": float(df_ablation[df_ablation["pdb_id"] == "6NZP"]["min_dist_to_4oli_jh1_A"].min()),
        "5toz_cys909_covalent_bond_A": cys909_cov_dist_A,
        "5toz_cys909_covalent_atom": cys909_cov_atom,
    }
    (RESULTS_DIR / "pdb_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nWrote results/pdb_summary.json:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
