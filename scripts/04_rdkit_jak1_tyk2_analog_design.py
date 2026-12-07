#!/usr/bin/env python3
"""Script 04: Live-Verified Multi-Source Chemical Provenance (RCSB CCD / ChEMBL / PubChem)
and 12-Compound Exit-Vector Analog Design (Series A: 10PI Povorcitinib; Series B: 8S9A Zasocitinib & 6NZP Deucravacitinib)
with Programmatic Chiral/CCD-Graph Attachment Verification.

All descriptors are framed strictly as in-silico physicochemical hypotheses (not measured potency or PK).

Outputs (tracked under results/):
  - results/rdkit_reference_compounds.csv
  - results/rdkit_jak1_tyk2_analog_panel.csv
  - results/rdkit_summary.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(__file__).resolve().parent.parent
CCD_CACHE = ROOT / ".cache" / "ccd"
API_CACHE = ROOT / ".cache" / "chem_api"
RESULTS_DIR = ROOT / "results"
for _d in (CCD_CACHE, API_CACHE, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


REFERENCE_SPECS = [
    ("Povorcitinib", "povorcitinib", "10PI", "A1C68", "Selective JAK1 JH1 (Phase 3)"),
    ("Deucravacitinib", "deucravacitinib", "6NZP", "LB7", "Allosteric TYK2 JH2 (FDA Approved)"),
    ("Zasocitinib", "zasocitinib", "8S9A", "ZSB", "Allosteric TYK2 JH2 (Phase 3)"),
    ("Upadacitinib", "upadacitinib", "", "", "Selective JAK1 JH1 (FDA Approved)"),
    ("Abrocitinib", "abrocitinib", "6BBU/6BBV", "D7D", "Selective JAK1 JH1 (FDA Approved)"),
    ("Ritlecitinib", "ritlecitinib", "5TOZ", "7H4", "Covalent JAK3/TEC JH1 (FDA Approved)"),
    ("Baricitinib", "baricitinib", "", "", "JAK1/JAK2 JH1 (FDA Approved)"),
    ("Tofacitinib", "tofacitinib", "", "", "Pan-JAK JH1 (FDA Approved)"),
]


def _get_json_cached(url: str, fname: str, sleep_s: float = 0.25) -> dict[str, Any]:
    cfile = API_CACHE / fname
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    time.sleep(sleep_s)
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    data = r.json()
    cfile.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _ensure_ccd_cif(ccd: str) -> Path:
    p = CCD_CACHE / f"{ccd}.cif"
    if not p.exists():
        r = requests.get(f"https://files.rcsb.org/ligands/download/{ccd}.cif", timeout=25)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def build_ccd_labeled_mol(ccd: str, stereo_smiles: str) -> tuple[Chem.Mol, dict[str, int]]:
    """Build stereo-resolved RDKit Mol whose atoms carry exact RCSB CCD atom_id labels.

    Constructs the exact CCD heavy-atom graph from the official RCSB CCD .cif, maps it onto
    the stereo-resolved canonical SMILES via graph isomorphism, and transfers every ccd_id
    onto the stereo-resolved RDKit Mol.
    """
    cif = _ensure_ccd_cif(ccd)
    mm = MMCIF2Dict(str(cif))
    ids = mm["_chem_comp_atom.atom_id"]
    elems = mm["_chem_comp_atom.type_symbol"]
    charges = mm.get("_chem_comp_atom.charge", ["0"] * len(ids))
    b1 = mm["_chem_comp_bond.atom_id_1"]
    b2 = mm["_chem_comp_bond.atom_id_2"]
    bo = mm["_chem_comp_bond.value_order"]

    rw = Chem.RWMol()
    ccd_idx: dict[str, int] = {}
    for aid, el, ch in zip(ids, elems, charges):
        if el.upper() in ("H", "D"):
            continue
        a = Chem.Atom(el.capitalize())
        try:
            a.SetFormalCharge(int(float(ch)))
        except Exception:
            pass
        a.SetProp("ccd_id", aid)
        ccd_idx[aid] = rw.AddAtom(a)
    bmap = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    for x, y, o in zip(b1, b2, bo):
        if x in ccd_idx and y in ccd_idx:
            rw.AddBond(ccd_idx[x], ccd_idx[y], bmap.get(o.upper(), Chem.BondType.SINGLE))
    ccd_mol = rw.GetMol()
    Chem.SanitizeMol(ccd_mol)

    # Strip explicit isotopes only for mapping onto stereo Mol, while keeping stereo Mol intact
    stereo_mol = Chem.MolFromSmiles(stereo_smiles)
    assert stereo_mol is not None
    stereo_no_iso = Chem.Mol(stereo_mol)
    for a in stereo_no_iso.GetAtoms():
        a.SetIsotope(0)
    stereo_no_iso = Chem.RemoveHs(stereo_no_iso)

    assert MolToInchiKey(ccd_mol)[:14] == MolToInchiKey(stereo_no_iso)[:14], (
        f"CCD {ccd} connectivity mismatch: {MolToInchiKey(ccd_mol)} vs {MolToInchiKey(stereo_no_iso)}"
    )
    match = stereo_no_iso.GetSubstructMatch(ccd_mol)
    assert len(match) == ccd_mol.GetNumAtoms() == stereo_no_iso.GetNumAtoms()

    # Map ccd_id onto heavy atoms of stereo_mol (accounting for explicit [2H] atoms if present)
    heavy_indices = [a.GetIdx() for a in stereo_mol.GetAtoms() if a.GetAtomicNum() > 1]
    assert len(heavy_indices) == stereo_no_iso.GetNumAtoms()
    # Map stereo_no_iso atom idx -> stereo_mol heavy atom idx (order preserved by RemoveHs)
    labeled_map: dict[str, int] = {}
    for ccd_i, no_iso_i in enumerate(match):
        cid = ccd_mol.GetAtomWithIdx(ccd_i).GetProp("ccd_id")
        orig_i = heavy_indices[no_iso_i]
        stereo_mol.GetAtomWithIdx(orig_i).SetProp("ccd_id", cid)
        labeled_map[cid] = orig_i
    return stereo_mol, labeled_map


def attach_substituent_at_ccd_atom(parent_mol: Chem.Mol, ccd_atom_id: str, sub_smiles: str) -> str:
    """Attach a substituent SMILES (first atom '*' dummy bond) onto exact ccd_atom_id,
    preserving all existing stereocenter 3D configurations."""
    target_idx = None
    for a in parent_mol.GetAtoms():
        if a.HasProp("ccd_id") and a.GetProp("ccd_id") == ccd_atom_id:
            target_idx = a.GetIdx()
            break
    if target_idx is None:
        raise RuntimeError(f"CCD atom {ccd_atom_id} not found")

    sub = Chem.MolFromSmiles(sub_smiles)
    assert sub is not None, f"Invalid substituent SMILES: {sub_smiles}"
    # Find dummy atom '*' and its neighbor
    dummy_idx = [a.GetIdx() for a in sub.GetAtoms() if a.GetAtomicNum() == 0][0]
    attach_nbr_idx = sub.GetAtomWithIdx(dummy_idx).GetNeighbors()[0].GetIdx()

    combo = Chem.CombineMols(parent_mol, sub)
    rw = Chem.RWMol(combo)
    offset = parent_mol.GetNumAtoms()
    rw.AddBond(target_idx, offset + attach_nbr_idx, Chem.BondType.SINGLE)
    rw.RemoveAtom(offset + dummy_idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def verify_exact_ccd_attachment(
    parent_labeled: Chem.Mol,
    analog_smiles: str,
    expected_ccd_atom_id: str,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Strict chiral CCD-graph attachment verification (NO achiral topology fallback!).

    Verifies that:
    1. Every heavy atom of parent_labeled maps into analog_mol with identical element, bond topology,
       and strictly preserved 3D stereocenter configurations (`useChirality=True` ONLY; inverted
       stereochemistry MUST fail!).
    2. Across ALL chiral substructure matches, the modified parent heavy-atom set is uniquely
       `{expected_ccd_atom_id}` (eliminating graph-symmetry ambiguity such as C9/C13 or C19/C20!).
    3. Every chiral center in the resulting analog has explicitly assigned stereochemistry (0 unassigned).
    """
    analog = Chem.MolFromSmiles(analog_smiles)
    if analog is None:
        if raise_on_fail:
            raise RuntimeError(f"RDKit failed to parse analog SMILES: {analog_smiles}")
        return {"verified_exact_ccd_attachment": False, "failure_reason": "invalid_smiles"}

    # Strip explicit deuterium atoms from both for heavy-atom graph comparison while keeping stereochemistry
    p_heavy = Chem.Mol(parent_labeled)
    for a in p_heavy.GetAtoms():
        a.SetIsotope(0)
    p_heavy = Chem.RemoveHs(p_heavy)
    p_orig_heavy = [a for a in parent_labeled.GetAtoms() if a.GetAtomicNum() > 1]
    for a_new, a_old in zip(p_heavy.GetAtoms(), p_orig_heavy):
        if a_old.HasProp("ccd_id"):
            a_new.SetProp("ccd_id", a_old.GetProp("ccd_id"))

    a_heavy = Chem.Mol(analog)
    for a in a_heavy.GetAtoms():
        a.SetIsotope(0)
    a_heavy = Chem.RemoveHs(a_heavy)

    # STRICT chiral + exhaustive symmetry match (uniquify=False enumerates symmetric ring atoms like C9/C13!)
    chiral_matches = a_heavy.GetSubstructMatches(p_heavy, uniquify=False, useChirality=True)
    if not chiral_matches:
        if raise_on_fail:
            raise RuntimeError(f"Strict chiral parent scaffold match FAILED (useChirality=True) for: {analog_smiles}")
        return {"verified_exact_ccd_attachment": False, "failure_reason": "chiral_substruct_mismatch"}

    all_modified_sets: set[tuple[str, ...]] = set()
    for m in chiral_matches:
        parent_set = set(m)
        modified: list[str] = []
        for p_idx, a_idx in enumerate(m):
            a_atom = a_heavy.GetAtomWithIdx(a_idx)
            ext_nbrs = [n.GetIdx() for n in a_atom.GetNeighbors() if n.GetIdx() not in parent_set]
            if ext_nbrs:
                modified.append(p_heavy.GetAtomWithIdx(p_idx).GetProp("ccd_id"))
        all_modified_sets.add(tuple(sorted(modified)))

    unique_unambiguous = all_modified_sets == {(expected_ccd_atom_id,)}
    p_chiral = Chem.FindMolChiralCenters(p_heavy, includeUnassigned=True)
    a_chiral = Chem.FindMolChiralCenters(a_heavy, includeUnassigned=True)
    unassigned_chiral = [c for c in a_chiral if c[1] == "?"]

    if not unique_unambiguous or len(unassigned_chiral) > 0:
        if raise_on_fail:
            raise RuntimeError(
                f"Strict CCD attachment/symmetry/stereo check FAILED: expected {{('{expected_ccd_atom_id}',)}}, "
                f"got {all_modified_sets}, unassigned_chiral={unassigned_chiral} for {analog_smiles}"
            )
        return {
            "verified_exact_ccd_attachment": False,
            "failure_reason": f"modified_sets={all_modified_sets}, unassigned={unassigned_chiral}",
        }

    return {
        "verified_exact_ccd_attachment": True,
        "modified_parent_ccd_atom": expected_ccd_atom_id,
        "n_modified_parent_atoms": 1,
        "added_heavy_atoms": int(a_heavy.GetNumAtoms() - p_heavy.GetNumAtoms()),
        "chiral_substruct_direct_match": True,
        "symmetry_unambiguous": True,
        "parent_chiral_centers": len(p_chiral),
        "analog_chiral_centers": len(a_chiral),
        "unassigned_chiral_centers": len(unassigned_chiral),
        "chiral_configuration": "; ".join(f"{idx}:{cfg}" for idx, cfg in a_chiral) if a_chiral else "Achiral",
    }


def compute_physchem(smiles: str, pains_cat: FilterCatalog.FilterCatalog, brenk_cat: FilterCatalog.FilterCatalog) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rotb = int(Lipinski.NumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_v = float(QED.qed(mol))
    pains = [e.GetDescription() for e in pains_cat.GetMatches(mol)]
    brenk = [e.GetDescription() for e in brenk_cat.GetMatches(mol)]
    lipinski_viol = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_pass = (tpsa <= 140.0) and (rotb <= 10)
    return {
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "inchikey": MolToInchiKey(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotb": rotb,
        "fsp3": round(fsp3, 3),
        "qed": round(qed_v, 3),
        "lipinski_violations": lipinski_viol,
        "veber_pass": veber_pass,
        "pains_count": len(pains),
        "pains_alerts": "; ".join(pains) if pains else "None",
        "brenk_count": len(brenk),
        "brenk_alerts": "; ".join(brenk) if brenk else "None",
    }


def main() -> None:
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    # ------------------------------------------------------------------
    # 1. Fetch live ChEMBL + PubChem + RCSB CCD provenance for 8 benchmarks
    # ------------------------------------------------------------------
    print("[1/3] Verifying live ChEMBL, PubChem, and RCSB CCD provenance for 8 JAK/TYK2 benchmarks...")
    ref_rows: list[dict[str, Any]] = []
    ref_smiles_map: dict[str, str] = {}

    for label, qname, pdb_id, ccd, cls in REFERENCE_SPECS:
        pc = _get_json_cached(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{qname}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,InChIKey/JSON",
            f"pubchem_{qname}.json",
        )
        pprops = pc["PropertyTable"]["Properties"][0]
        pc_cid = pprops["CID"]
        pc_ik = pprops["InChIKey"]

        ch = _get_json_cached(
            f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact={qname}",
            f"chembl_{qname}.json",
        )
        m0 = ch["molecules"][0]
        chembl_id = m0["molecule_chembl_id"]
        ch_smi = m0["molecule_structures"]["canonical_smiles"]
        ch_ik = m0["molecule_structures"]["standard_inchi_key"]

        ccd_ik = ""
        ccd_ik14_match: bool | None = None
        if ccd:
            mm = MMCIF2Dict(str(_ensure_ccd_cif(ccd)))
            types = mm.get("_pdbx_chem_comp_descriptor.type", [])
            descs = mm.get("_pdbx_chem_comp_descriptor.descriptor", [])
            ccd_ik = next((d for t, d in zip(types, descs) if t == "InChIKey"), "")

        phy = compute_physchem(ch_smi, pains_cat, brenk_cat)
        if ccd_ik:
            ccd_ik14_match = ccd_ik[:14] == ch_ik[:14]
        ref_smiles_map[label] = phy["canonical_smiles"]
        ref_rows.append(
            {
                "compound": label,
                "mechanism_class": cls,
                "pdb_id": pdb_id,
                "ccd_id": ccd,
                "chembl_id": chembl_id,
                "pubchem_cid": pc_cid,
                "chembl_inchikey": ch_ik,
                "pubchem_inchikey": pc_ik,
                "ccd_inchikey": ccd_ik,
                "chembl_pubchem_ik14_verified": (ch_ik[:14] == pc_ik[:14] == phy["inchikey"][:14]),
                "ccd_ik14_verified": ccd_ik14_match,
                "connectivity_ik14_verified": (ch_ik[:14] == pc_ik[:14] == phy["inchikey"][:14]),
                **phy,
            }
        )

    df_ref = pd.DataFrame(ref_rows)
    df_ref.to_csv(RESULTS_DIR / "rdkit_reference_compounds.csv", index=False)
    print(df_ref[["compound", "chembl_id", "pubchem_cid", "mw", "clogp", "tpsa", "qed", "pains_count", "connectivity_ik14_verified"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Load exact SASA & 4OLI ablation values from Script 03 outputs
    # ------------------------------------------------------------------
    df_10pi = pd.read_csv(RESULTS_DIR / "pdb_10pi_povorcitinib_sasa.csv").set_index("atom_id")
    df_4oli = pd.read_csv(RESULTS_DIR / "pdb_tyk2_4oli_multi_domain_ablation.csv")
    zsb_sasa = df_4oli[df_4oli["pdb_id"] == "8S9A"].set_index("atom_id")
    lb7_sasa = df_4oli[df_4oli["pdb_id"] == "6NZP"].set_index("atom_id")

    # Build CCD-atom-labeled stereo RDKit parents
    pov_parent, _ = build_ccd_labeled_mol("A1C68", ref_smiles_map["Povorcitinib"])
    zsb_parent, _ = build_ccd_labeled_mol("ZSB", ref_smiles_map["Zasocitinib"])
    lb7_parent, _ = build_ccd_labeled_mol("LB7", ref_smiles_map["Deucravacitinib"])

    # ------------------------------------------------------------------
    # 3. Synthesize & Programmatically Verify 12 Exit-Vector Analogs
    #    (100% symmetry-unambiguous unobstructed vectors; 0 new unassigned stereocenters;
    #     strict useChirality=True; strictly 2D in-silico physicochemical hypotheses!)
    # ------------------------------------------------------------------
    print("\n[2/3] Synthesizing and strictly verifying 12 crystal-guided exit-vector analogs...")
    analog_specs = [
        # Series A: 6 Povorcitinib (10PI:A1C68) JAK1 JH1 analogs on Rank #1 symmetry-unique exit vector C
        # (27.93 A^2 Chain A / 13.59 A^2 Chain B; (2S) stereocenter preserved; note Chain B His918 at 3.93 A constrains bulk)
        (
            "POV-A1", "Series A (JAK1 JH1 Povorcitinib)", "10PI", "A1C68", pov_parent, "C", "*O",
            "C-hydroxymethyl (-CH2OH)",
            "Neutral aliphatic alcohol; minimal pKa shift relative to parent; lowered LogD7.4 hypothesis",
            "2D in-silico lipophilicity-lowering hypothesis on Rank #1 solvent exit A1C68:C (27.93 A^2 Chain A; 13.59 A^2 Chain B), pending 3D docking and biochemical/PK validation",
        ),
        (
            "POV-A2", "Series A (JAK1 JH1 Povorcitinib)", "10PI", "A1C68", pov_parent, "C", "*OC",
            "C-methoxymethyl (-CH2OCH3)",
            "Neutral ether; unchanged ionization state; moderate LogD7.4 reduction without HBD penalty",
            "2D in-silico polar-ether hypothesis on Rank #1 solvent exit A1C68:C adding 1 HBA and 0 HBD within Veber oral space, pending docking and ADME testing",
        ),
        (
            "POV-A3", "Series A (JAK1 JH1 Povorcitinib)", "10PI", "A1C68", pov_parent, "C", "*F",
            "C-fluoromethyl (-CH2F)",
            "Weak inductive dipole; neutral at pH 7.4; near-iso-lipophilic LogD7.4 hypothesis",
            "2D in-silico compact monofluoro hypothesis on Rank #1 exit A1C68:C (minimal steric addition respecting Chain B His918 proximity), pending metabolic stability and potency assays",
        ),
        (
            "POV-A4", "Series A (JAK1 JH1 Povorcitinib)", "10PI", "A1C68", pov_parent, "C", "*C#N",
            "C-cyanomethyl (-CH2CN)",
            "Neutral dipolar nitrile; slightly reduced LogD7.4 with unchanged HBD=2",
            "2D in-silico dipolar nitrile hypothesis on Rank #1 exit A1C68:C increasing TPSA to 126.4 A^2 within Veber ceiling, pending docking and assay testing",
        ),
        (
            "POV-A5", "Series A (JAK1 JH1 Povorcitinib)", "10PI", "A1C68", pov_parent, "C", "*CO",
            "C-(2-hydroxyethyl) (-CH2CH2OH)",
            "Neutral primary alcohol; lowered LogD7.4 hypothesis (+1 HBD vs parent)",
            "2D in-silico compact homologous hydroxyethyl hypothesis on unobstructed Rank #1 exit A1C68:C (replacing buried C4), pending 3D Chain B His918 clearance and PK validation",
        ),
        (
            "POV-A6", "Series A (JAK1 JH1 Povorcitinib)", "10PI", "A1C68", pov_parent, "C", "*C1COC1",
            "C-(oxetan-3-ylmethyl)",
            "Neutral polar oxetane; unchanged HBD=2; modest TPSA increase (+9.2 A^2) with 0 new stereocenters",
            "2D in-silico achiral polar oxetane hypothesis on symmetry-unique Rank #1 exit A1C68:C (0 new chiral centers; note Chain B His918 spatial tolerance requires 3D docking validation)",
        ),
        # Series B: 6 Allosteric TYK2 JH2 (8S9A:ZSB & 6NZP:LB7) 4OLI-compatible analogs on 100% symmetry-unique vectors
        (
            "TYK-B1", "Series B (TYK2 JH2 Zasocitinib)", "8S9A", "ZSB", zsb_parent, "C27", "*OC",
            "C27-methoxy distal pyridyl",
            "Electron-donating 4-methoxy on 2-pyridyl raises pyridyl pKa (greater protonation/lower LogD7.4 vs parent)",
            "2D in-silico Veber-compliant distal-pyridyl hypothesis on Rank #1 4OLI-unobstructed exit ZSB:C27 (36.23 A^2, 21.1 A from modeled JH1, 0.00 A^2 occlusion), pending assay validation",
        ),
        (
            "TYK-B2", "Series B (TYK2 JH2 Zasocitinib)", "8S9A", "ZSB", zsb_parent, "C27", "*CO",
            "C27-hydroxymethyl distal pyridyl",
            "Minimal pyridyl pKa perturbation; +1 HBD and TPSA > 140 A^2 shift toward lower LogD7.4/gut-restricted profile",
            "2D in-silico high-TPSA peripheral/gut-restricted hypothesis on Rank #1 unobstructed exit ZSB:C27 (0.00 A^2 modeled JH1 occlusion), pending permeability and potency validation",
        ),
        (
            "TYK-B3", "Series B (TYK2 JH2 Zasocitinib)", "8S9A", "ZSB", zsb_parent, "C28", "*F",
            "C28-fluoro distal pyridyl",
            "Inductively withdrawing 5-fluoro lowers 2-pyridyl pKa (less basicity/higher neutral fraction at pH 7.4 vs TYK-B1)",
            "2D in-silico compact fluoro hypothesis on Rank #2 unobstructed exit ZSB:C28 (35.47 A^2, 21.4 A from modeled JH1, 0.00 A^2 occlusion), pending metabolic and assay validation",
        ),
        (
            "TYK-B4", "Series B (TYK2 JH2 Deucravacitinib)", "6NZP", "LB7", lb7_parent, "C18", "*CO",
            "C18 2-hydroxyethyl triazole (N-CD3 retained)",
            "Neutral triazole alcohol; TPSA 156.2 A^2 (>140 A^2) lowers LogD7.4 toward peripheral/gut-restricted space",
            "2D in-silico high-TPSA 2-hydroxyethyl hypothesis on symmetry-unique Rank #1 exit LB7:C18 (38.49 A^2, 21.2 A from modeled JH1, 0.00 A^2 occlusion; N-CD3 preserved), pending testing",
        ),
        (
            "TYK-B5", "Series B (TYK2 JH2 Deucravacitinib)", "6NZP", "LB7", lb7_parent, "C18", "*COC",
            "C18 2-methoxyethyl triazole (N-CD3 retained)",
            "Neutral triazole ether; zero extra HBD; TPSA 145.2 A^2 slightly above Veber oral threshold",
            "2D in-silico zero-HBD-penalty ether hypothesis on Rank #1 exit LB7:C18 (21.2 A from modeled JH1, 0.00 A^2 occlusion; N-CD3 preserved), pending permeability/potency testing",
        ),
        (
            "TYK-B6", "Series B (TYK2 JH2 Deucravacitinib)", "6NZP", "LB7", lb7_parent, "C18", "*CF",
            "C18 2-fluoroethyl triazole (N-CD3 retained)",
            "Weakly polar fluoroethyl; neutral at pH 7.4; preserves parent TPSA 135.95 A^2 within Veber space",
            "2D in-silico Veber-compliant fluoroethyl hypothesis on symmetry-unique Rank #1 exit LB7:C18 (38.49 A^2, 21.2 A from modeled JH1, 0.00 A^2 occlusion; 0 chiral centers; N-CD3 preserved), pending testing",
        ),
    ]

    analog_rows: list[dict[str, Any]] = []
    for aid, series, pdb_id, ccd, p_mol, ccd_atom, sub_smi, edit_lbl, pka_note, rationale in analog_specs:
        smi = attach_substituent_at_ccd_atom(p_mol, ccd_atom, sub_smi)
        ver = verify_exact_ccd_attachment(p_mol, smi, ccd_atom, raise_on_fail=True)
        phy = compute_physchem(smi, pains_cat, brenk_cat)

        if phy["pains_count"] != 0:
            raise RuntimeError(f"PAINS alert triggered for {aid}: {phy['pains_alerts']}")

        if pdb_id == "10PI":
            parent_sasa = float(df_10pi.loc[ccd_atom, "chainA_bound_sasa_A2"])
            sasa_rank = int(df_10pi.loc[ccd_atom, "sasa_rank"])
            jh1_occ = float("nan")
            dist_jh1 = float("nan")
            parent_name = "Povorcitinib"
        elif pdb_id == "8S9A":
            parent_sasa = float(zsb_sasa.loc[ccd_atom, "native_chainA_sasa_A2"])
            sasa_rank = int(zsb_sasa.loc[ccd_atom, "sasa_rank_within_ligand"])
            jh1_occ = float(zsb_sasa.loc[ccd_atom, "delta_sasa_jh1_occlusion_A2"])
            dist_jh1 = float(zsb_sasa.loc[ccd_atom, "min_dist_to_4oli_jh1_A"])
            parent_name = "Zasocitinib"
        else:
            parent_sasa = float(lb7_sasa.loc[ccd_atom, "native_chainA_sasa_A2"])
            sasa_rank = int(lb7_sasa.loc[ccd_atom, "sasa_rank_within_ligand"])
            jh1_occ = float(lb7_sasa.loc[ccd_atom, "delta_sasa_jh1_occlusion_A2"])
            dist_jh1 = float(lb7_sasa.loc[ccd_atom, "min_dist_to_4oli_jh1_A"])
            parent_name = "Deucravacitinib"

        analog_rows.append(
            {
                "analog_id": aid,
                "series": series,
                "parent_drug": parent_name,
                "source_pdb": pdb_id,
                "parent_ccd": ccd,
                "guiding_exit_vector_ccd": ccd_atom,
                "modified_parent_ccd_atom": ver["modified_parent_ccd_atom"],
                "sasa_rank_in_parent": sasa_rank,
                "parent_atom_bound_sasa_A2": round(parent_sasa, 3),
                "4oli_jh1_occlusion_A2": jh1_occ,
                "min_dist_to_4oli_jh1_A": dist_jh1,
                "modification": edit_lbl,
                "verified_exact_ccd_attachment": ver["verified_exact_ccd_attachment"],
                "n_modified_parent_atoms": ver["n_modified_parent_atoms"],
                "added_heavy_atoms": ver["added_heavy_atoms"],
                "chiral_substruct_direct_match": ver["chiral_substruct_direct_match"],
                "symmetry_unambiguous": ver["symmetry_unambiguous"],
                "parent_chiral_centers": ver["parent_chiral_centers"],
                "analog_chiral_centers": ver["analog_chiral_centers"],
                "unassigned_chiral_centers": ver["unassigned_chiral_centers"],
                "chiral_configuration": ver["chiral_configuration"],
                **phy,
                "pka_logd_hypothesis": pka_note,
                "hypothesis_rationale": rationale,
            }
        )

    # Mandatory negative control self-test: inverting (2S) -> (2R) on Povorcitinib MUST fail verify_exact_ccd_attachment!
    inv_smi = ref_smiles_map["Povorcitinib"].replace("[C@@H]", "[C@H]")
    assert inv_smi != ref_smiles_map["Povorcitinib"]
    inv_check = verify_exact_ccd_attachment(pov_parent, inv_smi, "C", raise_on_fail=False)
    if inv_check["verified_exact_ccd_attachment"] is not False:
        raise RuntimeError("Chiral validator negative self-test FAILED: inverted stereocenter was not rejected!")

    df_analogs = pd.DataFrame(analog_rows)
    df_analogs.to_csv(RESULTS_DIR / "rdkit_jak1_tyk2_analog_panel.csv", index=False)
    print(
        df_analogs[
            [
                "analog_id",
                "parent_drug",
                "guiding_exit_vector_ccd",
                "modified_parent_ccd_atom",
                "parent_atom_bound_sasa_A2",
                "mw",
                "clogp",
                "tpsa",
                "qed",
                "pains_count",
                "analog_chiral_centers",
                "unassigned_chiral_centers",
                "verified_exact_ccd_attachment",
            ]
        ].to_string(index=False)
    )

    ccd_checked = df_ref["ccd_ik14_verified"].dropna()
    summary = {
        "n_reference_compounds": int(len(df_ref)),
        "n_chembl_pubchem_ik14_verified": int(df_ref["chembl_pubchem_ik14_verified"].sum()),
        "n_reference_with_ccd": int(len(ccd_checked)),
        "n_ccd_ik14_matched_noncovalent": int(ccd_checked.astype(bool).sum()),
        "ccd_mismatch_explanation": "5TOZ:7H4 is the saturated post-reaction covalent adduct of ritlecitinib; connectivity differs from unreacted free drug",
        "all_reference_ik14_verified": bool(df_ref["chembl_pubchem_ik14_verified"].all()),
        "n_analogs": int(len(df_analogs)),
        "n_series_a_povorcitinib": int((df_analogs["parent_drug"] == "Povorcitinib").sum()),
        "n_series_b_tyk2_allosteric": int((df_analogs["parent_drug"].isin(["Zasocitinib", "Deucravacitinib"])).sum()),
        "all_exact_ccd_verified": bool(df_analogs["verified_exact_ccd_attachment"].all()),
        "all_symmetry_unambiguous": bool(df_analogs["symmetry_unambiguous"].all()),
        "all_zero_unassigned_chiral": bool((df_analogs["unassigned_chiral_centers"] == 0).all()),
        "inverted_stereo_negative_test_rejected": True,
        "all_zero_pains": bool((df_analogs["pains_count"] == 0).all()),
        "all_zero_brenk": bool((df_analogs["brenk_count"] == 0).all()),
        "n_veber_pass": int(df_analogs["veber_pass"].sum()),
        "all_veber_pass": bool(df_analogs["veber_pass"].all()),
        "qed_range": [round(float(df_analogs["qed"].min()), 3), round(float(df_analogs["qed"].max()), 3)],
        "mw_range": [round(float(df_analogs["mw"].min()), 2), round(float(df_analogs["mw"].max()), 2)],
    }
    (RESULTS_DIR / "rdkit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[3/3] Wrote results/rdkit_summary.json:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
