#!/usr/bin/env python3
"""Script 01: Open Targets v4 Genetics, gnomAD Constraint, ClinVar/UniProt Verification,
and Multi-Cohort Human Autoimmune Skin GEO Transcriptomics (4 Independent Series).

Outputs (tracked under results/):
  - results/opentargets_jak_tyk2_scores.csv
  - results/gnomad_jak_tyk2_constraint.csv
  - results/clinvar_uniprot_variants.csv
  - results/geo_skin_cohort_summary.csv
  - results/geo_skin_de_results.csv
  - results/geo_skin_paired_sensitivity.csv
  - results/genomics_summary.json
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
GEO_CACHE = CACHE_DIR / "geo"
API_CACHE = CACHE_DIR / "genomics_api"
RESULTS_DIR = ROOT / "results"
for _d in (GEO_CACHE, API_CACHE, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

USER_AGENT = "JAK1-TYK2-Allosteric-Selectivity-Atlas/1.0"

TARGETS = {
    "TYK2": "ENSG00000105397",
    "JAK1": "ENSG00000162434",
    "JAK2": "ENSG00000096968",
    "JAK3": "ENSG00000105639",
    "STAT1": "ENSG00000115415",
    "STAT3": "ENSG00000168610",
    "STAT6": "ENSG00000166888",
}

DISEASES = {
    "MONDO_0005083": "Psoriasis",
    "MONDO_0004980": "Atopic dermatitis",
    "MONDO_0006559": "Hidradenitis suppurativa",
    "MONDO_0005340": "Alopecia areata",
    "MONDO_0008661": "Vitiligo",
    "MONDO_0008383": "Rheumatoid arthritis",
    "MONDO_0005101": "Ulcerative colitis",
    "MONDO_0007915": "Systemic lupus erythematosus",
}

PANEL_GENES = [
    "TYK2",
    "JAK1",
    "JAK2",
    "JAK3",
    "STAT1",
    "STAT3",
    "STAT4",
    "STAT6",
    "IL23A",
    "IL17A",
    "IL31RA",
    "OSMR",
]

AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}

CLINVAR_VARIANTS = [
    {
        "gene": "TYK2",
        "uniprot": "P29597",
        "clinvar_uid": "137869",
        "expected_accession": "VCV000137869",
        "expected_hgvs_c": "NM_003331.5(TYK2):c.3310C>G",
        "expected_protein": "p.Pro1104Ala",
        "expected_rsid": "rs34536443",
        "aa_pos": 1104,
        "ref_aa": "P",
        "alt_aa": "A",
        "domain": "JH1 kinase",
        "mechanism": "True protective coding hypomorph across PsO/SLE/RA/IBD/MS (reduces IL-12/IL-23/IFN-I pSTAT; homozygous mycobacterial risk)",
    },
    {
        "gene": "TYK2",
        "uniprot": "P29597",
        "clinvar_uid": "259043",
        "expected_accession": "VCV000259043",
        "expected_hgvs_c": "NM_003331.5(TYK2):c.2051T>G",
        "expected_protein": "p.Ile684Ser",
        "expected_rsid": "rs12720356",
        "aa_pos": 684,
        "ref_aa": "I",
        "alt_aa": "S",
        "domain": "JH2 pseudokinase",
        "mechanism": "Directionally discordant JH2 variant: protective against psoriasis, increases risk of Crohn's disease, ulcerative colitis, and ankylosing spondylitis; Dendrou et al. functional assays did not support reduced TYK2 signaling",
    },
    {
        "gene": "TYK2",
        "uniprot": "P29597",
        "clinvar_uid": "224887",
        "expected_accession": "VCV000224887",
        "expected_hgvs_c": "NM_003331.5(TYK2):c.149del",
        "expected_protein": "p.Ser50fs",
        "expected_rsid": "rs879253732",
        "aa_pos": 50,
        "ref_aa": "S",
        "alt_aa": "fs",
        "domain": "FERM",
        "mechanism": "Mendelian autosomal-recessive complete TYK2 deficiency (IMD35; mycobacterial/viral)",
    },
    {
        "gene": "TYK2",
        "uniprot": "P29597",
        "clinvar_uid": "1425910",
        "expected_accession": "VCV001425910",
        "expected_hgvs_c": "NM_003331.5(TYK2):c.2393G>A",
        "expected_protein": "p.Trp798Ter",
        "expected_rsid": "rs2145184643",
        "aa_pos": 798,
        "ref_aa": "W",
        "alt_aa": "*",
        "domain": "JH2 pseudokinase",
        "mechanism": "Mendelian nonsense LoF in TYK2 JH2 (IMD35 immunodeficiency)",
    },
    {
        "gene": "JAK1",
        "uniprot": "P23458",
        "clinvar_uid": "225075",
        "expected_accession": "VCV000225075",
        "expected_hgvs_c": "NM_002227.4(JAK1):c.1901C>A",
        "expected_protein": "p.Ala634Asp",
        "expected_rsid": "rs869312953",
        "aa_pos": 634,
        "ref_aa": "A",
        "alt_aa": "D",
        "domain": "JH2 pseudokinase",
        "mechanism": "Germline JAK1 GoF causing severe autoinflammatory dermatitis & hypereosinophilia",
    },
    {
        "gene": "JAK1",
        "uniprot": "P23458",
        "clinvar_uid": "977461",
        "expected_accession": "VCV000977461",
        "expected_hgvs_c": "NM_002227.4(JAK1):c.2108G>T",
        "expected_protein": "p.Ser703Ile",
        "expected_rsid": "rs1655173102",
        "aa_pos": 703,
        "ref_aa": "S",
        "alt_aa": "I",
        "domain": "JH2 pseudokinase",
        "mechanism": "Germline/mosaic JAK1 GoF causing autoinflammatory dermatitis, enteritis & eosinophilia",
    },
    {
        "gene": "JAK2",
        "uniprot": "O60674",
        "clinvar_uid": "14662",
        "expected_accession": "VCV000014662",
        "expected_hgvs_c": "NM_004972.4(JAK2):c.1849G>T",
        "expected_protein": "p.Val617Phe",
        "expected_rsid": "rs77375493",
        "aa_pos": 617,
        "ref_aa": "V",
        "alt_aa": "F",
        "domain": "JH2 pseudokinase",
        "mechanism": "Somatic JAK2 JH2 GoF driver of myeloproliferative neoplasms (highlights hematopoietic EPO/TPO axis)",
    },
    {
        "gene": "JAK3",
        "uniprot": "P52333",
        "clinvar_uid": "9360",
        "expected_accession": "VCV000009360",
        "expected_hgvs_c": "NM_000215.4(JAK3):c.299A>G",
        "expected_protein": "p.Tyr100Cys",
        "expected_rsid": "rs137852624",
        "aa_pos": 100,
        "ref_aa": "Y",
        "alt_aa": "C",
        "domain": "FERM",
        "mechanism": "Mendelian autosomal-recessive T-B+NK- SCID (abolishes common gamma-chain binding)",
    },
]

GEO_FILES = {
    "GSE121212_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121212/matrix/GSE121212_series_matrix.txt.gz",
    "GSE121212_readcount.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121212/suppl/GSE121212_readcount.txt.gz",
    "GSE13355_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/GSE13355/matrix/GSE13355_series_matrix.txt.gz",
    "GSE68801_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE68nnn/GSE68801/matrix/GSE68801_series_matrix.txt.gz",
    "GSE151243_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE151nnn/GSE151243/matrix/GSE151243_series_matrix.txt.gz",
    "GSE151243_Raw_gene_counts_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE151nnn/GSE151243/suppl/GSE151243_Raw_gene_counts_matrix.txt.gz",
}


def http_get_json(url: str, cache_name: str, data: bytes | None = None, headers: dict[str, str] | None = None, sleep_s: float = 0.4) -> Any:
    cfile = API_CACHE / cache_name
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    time.sleep(sleep_s)
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=40) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    cfile.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def fetch_opentargets() -> tuple[pd.DataFrame, pd.DataFrame]:
    query = """
    query($id: String!) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          score
          exp
          obs
          oe
          oeLower
          oeUpper
        }
        associatedDiseases(page: {index: 0, size: 1000}) {
          count
          rows {
            disease { id name }
            score
            datatypeScores { id score }
          }
        }
      }
    }
    """
    score_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []

    for sym, ensg in TARGETS.items():
        body = json.dumps({"query": query, "variables": {"id": ensg}}).encode("utf-8")
        res = http_get_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_{sym}.json",
            data=body,
            headers={"Content-Type": "application/json"},
            sleep_s=0.35,
        )
        t = res["data"]["target"]
        gc_map = {c["constraintType"]: c for c in (t.get("geneticConstraint") or [])}
        lof = gc_map.get("lof", {})
        mis = gc_map.get("mis", {})
        syn = gc_map.get("syn", {})
        constraint_rows.append(
            {
                "gene": sym,
                "ensembl_id": ensg,
                "approved_name": t["approvedName"],
                "gnomad_lof_oe": round(float(lof.get("oe", np.nan)), 4),
                "gnomad_loeuf": round(float(lof.get("oeUpper", np.nan)), 4),
                "gnomad_pli": float(lof.get("score", np.nan)),
                "gnomad_lof_obs": lof.get("obs"),
                "gnomad_lof_exp": round(float(lof.get("exp", np.nan)), 2),
                "gnomad_mis_z": round(float(mis.get("score", np.nan)), 4),
                "gnomad_mis_oe": round(float(mis.get("oe", np.nan)), 4),
                "gnomad_syn_oe": round(float(syn.get("oe", np.nan)), 4),
                "constraint_source": "Open Targets v4 GraphQL gnomAD constraint table",
            }
        )

        # Fetch all rows matching our 8 diseases (paginate if count > 1000)
        assoc_map: dict[str, dict[str, Any]] = {}
        for row in t["associatedDiseases"]["rows"]:
            did = row["disease"]["id"]
            if did in DISEASES:
                assoc_map[did] = row
        total_cnt = t["associatedDiseases"]["count"]
        if len(assoc_map) < len(DISEASES) and total_cnt > 1000:
            pages = math.ceil(total_cnt / 1000)
            for p_idx in range(1, min(pages, 6)):
                q_page = query.replace("index: 0", f"index: {p_idx}")
                res_p = http_get_json(
                    "https://api.platform.opentargets.org/api/v4/graphql",
                    f"ot_{sym}_p{p_idx}.json",
                    data=json.dumps({"query": q_page, "variables": {"id": ensg}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    sleep_s=0.35,
                )
                for row in res_p["data"]["target"]["associatedDiseases"]["rows"]:
                    did = row["disease"]["id"]
                    if did in DISEASES:
                        assoc_map[did] = row
                if len(assoc_map) == len(DISEASES):
                    break

        for did, dname in DISEASES.items():
            row = assoc_map.get(did)
            if row:
                dt = {d["id"]: round(float(d["score"]), 4) for d in row.get("datatypeScores", [])}
                score_rows.append(
                    {
                        "gene": sym,
                        "ensembl_id": ensg,
                        "disease_id": did,
                        "disease_name": dname,
                        "ot_overall_score": round(float(row["score"]), 4),
                        "genetic_association": dt.get("genetic_association", 0.0),
                        "clinical": dt.get("clinical", 0.0),
                        "literature": dt.get("literature", 0.0),
                        "affected_pathway": dt.get("affected_pathway", 0.0),
                        "rna_expression": dt.get("rna_expression", 0.0),
                        "animal_model": dt.get("animal_model", 0.0),
                    }
                )
            else:
                score_rows.append(
                    {
                        "gene": sym,
                        "ensembl_id": ensg,
                        "disease_id": did,
                        "disease_name": dname,
                        "ot_overall_score": 0.0,
                        "genetic_association": 0.0,
                        "clinical": 0.0,
                        "literature": 0.0,
                        "affected_pathway": 0.0,
                        "rna_expression": 0.0,
                        "animal_model": 0.0,
                    }
                )

    df_scores = pd.DataFrame(score_rows)
    df_const = pd.DataFrame(constraint_rows)
    df_scores.to_csv(RESULTS_DIR / "opentargets_jak_tyk2_scores.csv", index=False)
    df_const.to_csv(RESULTS_DIR / "gnomad_jak_tyk2_constraint.csv", index=False)
    return df_scores, df_const


def verify_clinvar_record_exact(
    rec: dict[str, Any],
    expected_hgvs_c: str,
    expected_protein: str,
    expected_rsid: str,
    expected_accession: str,
) -> tuple[bool, bool, bool, list[str]]:
    """Strict token-bounded ClinVar verification preventing prefix collisions (e.g. c.149del vs c.149delinsAA)
    and verifying exact VCV accession + non-empty dbSNP rsID match."""
    title = str(rec.get("title", "")).strip()
    accession = str(rec.get("accession", "")).strip()
    vs = (rec.get("variation_set") or [{}])[0]
    dbsnp_ids = [
        f"rs{x.get('db_id')}"
        for x in (vs.get("variation_xrefs") or [])
        if str(x.get("db_source", "")).lower() == "dbsnp" and str(x.get("db_id", "")).strip()
    ]
    # Exact regex match on the full ClinVar title token structure: "<hgvs_c> (<p.Change>)" or exact token boundaries
    exact_cdna_re = re.compile(rf"(?:^|\s){re.escape(expected_hgvs_c)}(?:$|\s|\()")
    exact_prot_re = re.compile(rf"(?:^|\s|\(){re.escape(expected_protein)}(?:$|\s|\))")
    hgvs_clinvar_verified = bool(exact_cdna_re.search(title)) and bool(exact_prot_re.search(title))
    accession_verified = bool(expected_accession) and (accession == expected_accession)
    rsid_allele_verified = bool(expected_rsid) and (expected_rsid in dbsnp_ids)
    return hgvs_clinvar_verified, accession_verified, rsid_allele_verified, dbsnp_ids


def fetch_clinvar_and_uniprot() -> pd.DataFrame:
    uniprot_seqs: dict[str, tuple[str, int]] = {}
    for acc in sorted({v["uniprot"] for v in CLINVAR_VARIANTS}):
        u = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
        payload = http_get_json(u, f"uniprot_{acc}.json", sleep_s=0.3)
        seq = payload["sequence"]["value"]
        uniprot_seqs[acc] = (seq, int(payload["sequence"]["length"]))

    uids = [v["clinvar_uid"] for v in CLINVAR_VARIANTS]
    cv_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=clinvar&id={','.join(uids)}&retmode=json"
    cv_payload = http_get_json(cv_url, "clinvar_variants_esummary.json", sleep_s=0.45)
    cv_res = cv_payload["result"]

    rows: list[dict[str, Any]] = []
    for v in CLINVAR_VARIANTS:
        seq, seq_len = uniprot_seqs[v["uniprot"]]
        pos = v["aa_pos"]
        obs_aa = seq[pos - 1] if 1 <= pos <= seq_len else "?"
        uniprot_pos_verified = obs_aa == v["ref_aa"]

        rec = cv_res.get(v["clinvar_uid"], {})
        title = str(rec.get("title", "")).strip()
        accession = str(rec.get("accession", "")).strip()
        clnsig = str(rec.get("germline_classification", {}).get("description", ""))
        review_status = str(rec.get("germline_classification", {}).get("review_status", ""))
        hgvs_clinvar_verified, accession_verified, rsid_allele_verified, dbsnp_ids = verify_clinvar_record_exact(
            rec,
            expected_hgvs_c=v["expected_hgvs_c"],
            expected_protein=v["expected_protein"],
            expected_rsid=v["expected_rsid"],
            expected_accession=v["expected_accession"],
        )

        if not (uniprot_pos_verified and hgvs_clinvar_verified and accession_verified and rsid_allele_verified):
            raise RuntimeError(
                f"Verification failed for {v['gene']} {v['expected_protein']}: "
                f"uniprot={uniprot_pos_verified} ({obs_aa} vs {v['ref_aa']}), "
                f"hgvs={hgvs_clinvar_verified} (title={title}), "
                f"accession={accession_verified} ({accession} vs {v['expected_accession']}), "
                f"rsid={rsid_allele_verified} (dbsnp={dbsnp_ids})"
            )

        rows.append(
            {
                "gene": v["gene"],
                "uniprot_acc": v["uniprot"],
                "protein_length": seq_len,
                "aa_position": pos,
                "uniprot_ref_aa": obs_aa,
                "expected_protein_change": v["expected_protein"],
                "domain": v["domain"],
                "clinvar_uid": v["clinvar_uid"],
                "clinvar_accession": accession,
                "clinvar_accession_verified": accession_verified,
                "clinvar_title": title,
                "clinvar_clinical_significance": clnsig,
                "clinvar_review_status": review_status,
                "rsid": v["expected_rsid"],
                "uniprot_residue_verified": uniprot_pos_verified,
                "hgvs_clinvar_verified": hgvs_clinvar_verified,
                "rsid_allele_verified": rsid_allele_verified,
                "biological_mechanism": v["mechanism"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "clinvar_uniprot_variants.csv", index=False)
    return df


def fetch_mygene_panel() -> dict[str, dict[str, Any]]:
    q = urllib.parse.urlencode(
        {
            "q": ",".join(PANEL_GENES),
            "scopes": "symbol",
            "species": "human",
            "fields": "symbol,ensembl.gene,reporter.HG-U133_Plus_2,uniprot.Swiss-Prot",
        }
    ).encode("utf-8")
    mg = http_get_json(
        "https://mygene.info/v3/query",
        "mygene_panel_12.json",
        data=q,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        sleep_s=0.35,
    )
    panel: dict[str, dict[str, Any]] = {}
    for row in mg:
        sym = row.get("query")
        if sym not in PANEL_GENES or sym in panel:
            continue
        ens = row.get("ensembl", {})
        if isinstance(ens, list):
            ens_ids = [e.get("gene") for e in ens if e.get("gene")]
        else:
            ens_ids = [ens.get("gene")] if ens.get("gene") else []
        probes = row.get("reporter", {}).get("HG-U133_Plus_2", [])
        if isinstance(probes, str):
            probes = [probes]
        panel[sym] = {"ensembl_ids": ens_ids, "gpl570_probes": sorted(set(probes))}
    return panel


def ensure_geo_files() -> None:
    for fname, url in GEO_FILES.items():
        dst = GEO_CACHE / fname
        if not dst.exists():
            time.sleep(0.4)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as fh:
                fh.write(resp.read())


def parse_series_matrix_meta(gz_path: Path) -> dict[str, list[list[str]]]:
    meta: dict[str, list[list[str]]] = collections.defaultdict(list)
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = line.rstrip("\r\n").split("\t")
                meta[parts[0]].append([p.strip('"') for p in parts[1:]])
    return meta


def parse_gpl570_matrix_for_probes(gz_path: Path, target_probes: set[str]) -> pd.DataFrame:
    header: list[str] | None = None
    rows: dict[str, list[float]] = {}
    in_table = False
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if not in_table:
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\r\n").split("\t")
            if header is None:
                header = [p.strip('"') for p in parts[1:]]
                continue
            probe_id = parts[0].strip('"')
            if probe_id in target_probes:
                vals = [float(x) if x not in ("", "null", "NA", "NaN") else np.nan for x in parts[1:]]
                rows[probe_id] = vals
    assert header is not None
    return pd.DataFrame.from_dict(rows, orient="index", columns=header)


def hedges_g_unpaired(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """Unpaired Hedges' g (small-sample corrected Cohen's d) + Welch two-sided t-test + log2FC."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    log2fc = mx - my
    sx2, sy2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    s_pool = math.sqrt(((nx - 1) * sx2 + (ny - 1) * sy2) / (nx + ny - 2))
    df = nx + ny - 2
    j_corr = 1.0 - (3.0 / (4.0 * df - 1.0))
    g = ((mx - my) / s_pool) * j_corr if s_pool > 0 else 0.0
    se_g = math.sqrt((nx + ny) / (nx * ny) + (g * g) / (2.0 * (nx + ny)))
    t_stat, p_val = stats.ttest_ind(x, y, equal_var=False)
    return g, g - 1.959964 * se_g, g + 1.959964 * se_g, log2fc, float(p_val)


def cohens_dz_paired(x_case: np.ndarray, x_ctrl: np.ndarray) -> tuple[float, float, float, float, float]:
    """Paired Cohen's dz = mean(diff)/sd(diff) + two-sided paired t-test + mean log2FC."""
    diff = np.asarray(x_case, dtype=float) - np.asarray(x_ctrl, dtype=float)
    n = len(diff)
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    dz = md / sd if sd > 0 else 0.0
    se_dz = math.sqrt((1.0 / n) + (dz * dz) / (2.0 * n))
    t_stat, p_val = stats.ttest_rel(x_case, x_ctrl)
    return dz, dz - 1.959964 * se_dz, dz + 1.959964 * se_dz, md, float(p_val)


def log2_cpm(counts_df: pd.DataFrame) -> pd.DataFrame:
    lib_sizes = counts_df.sum(axis=0).replace(0, np.nan)
    cpm = counts_df.div(lib_sizes, axis=1) * 1e6
    return np.log2(cpm + 1.0)


def analyze_geo_cohorts(panel_map: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ensure_geo_files()

    cohort_summaries: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    paired_sens_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. GSE121212 (RNA-seq: Psoriasis, Atopic Dermatitis, Healthy CTRL)
    # ------------------------------------------------------------------
    meta121 = parse_series_matrix_meta(GEO_CACHE / "GSE121212_series_matrix.txt.gz")
    titles121 = meta121["!Sample_title"][0]
    cond121 = [s.split(": ", 1)[1] for s in meta121["!Sample_characteristics_ch1"][0]]
    skin121 = [s.split(": ", 1)[1] for s in meta121["!Sample_characteristics_ch1"][1]]
    df121_raw = pd.read_csv(GEO_CACHE / "GSE121212_readcount.txt.gz", sep="\t", index_col=0)
    df121_logcpm = log2_cpm(df121_raw)

    ctrl_cols = [t for t, c, s in zip(titles121, cond121, skin121) if c == "CTRL" and s == "healthy" and t in df121_logcpm.columns]
    pso_l_cols = [t for t, c, s in zip(titles121, cond121, skin121) if c == "PSO" and s == "lesional" and t in df121_logcpm.columns]
    pso_nl_cols = [t for t, c, s in zip(titles121, cond121, skin121) if c == "PSO" and s == "non-lesional" and t in df121_logcpm.columns]
    ad_l_subacute_cols = [t for t, c, s in zip(titles121, cond121, skin121) if c == "AD" and s == "lesional" and t in df121_logcpm.columns]
    ad_l_cols = [t for t, c, s in zip(titles121, cond121, skin121) if c == "AD" and s in ("lesional", "chronic_lesion") and t in df121_logcpm.columns]
    ad_nl_cols = [t for t, c, s in zip(titles121, cond121, skin121) if c == "AD" and s == "non-lesional" and t in df121_logcpm.columns]

    # Verify 100% unique subject IDs in each group
    def _pid(t: str) -> str:
        return "_".join(t.split("_")[:2])

    assert len({_pid(t) for t in ctrl_cols}) == len(ctrl_cols) == 38
    assert len({_pid(t) for t in pso_l_cols}) == len(pso_l_cols) == 28
    assert len({_pid(t) for t in ad_l_subacute_cols}) == len(ad_l_subacute_cols) == 21
    assert len({_pid(t) for t in ad_l_cols}) == len(ad_l_cols) == 27  # 21 GEO-labeled 'lesional' (>72 h subacute-to-chronic) + 6 'chronic_lesion', 27 unique AD patients

    cohort_summaries.append(
        {
            "gse_id": "GSE121212",
            "disease": "Psoriasis (PsO)",
            "platform": "RNA-seq (GPL16791, log2[CPM+1])",
            "total_series_biospecimens": len(titles121),
            "contrast_id": "GSE121212_PsO_L_vs_CTRL",
            "contrast_design": "Unpaired Lesional vs. Healthy Control (shared n=38 CTRL with AD)",
            "effect_metric": "Hedges' g",
            "n_case": len(pso_l_cols),
            "n_control": len(ctrl_cols),
            "unique_case_subjects": len({_pid(t) for t in pso_l_cols}),
            "unique_control_subjects": len({_pid(t) for t in ctrl_cols}),
            "citation": "Tsoi et al., J Invest Dermatol 2019 (PMID:30641038)",
        }
    )
    cohort_summaries.append(
        {
            "gse_id": "GSE121212",
            "disease": "Atopic Dermatitis (AD)",
            "platform": "RNA-seq (GPL16791, log2[CPM+1])",
            "total_series_biospecimens": len(titles121),
            "contrast_id": "GSE121212_AD_L_vs_CTRL",
            "contrast_design": "Unpaired Lesional AD (n=27 unique patients: 21 'lesional' [>72 h subacute-to-chronic] + 6 'chronic_lesion') vs. Healthy Control (shared n=38 CTRL)",
            "effect_metric": "Hedges' g",
            "n_case": len(ad_l_cols),
            "n_control": len(ctrl_cols),
            "unique_case_subjects": len({_pid(t) for t in ad_l_cols}),
            "unique_control_subjects": len({_pid(t) for t in ctrl_cols}),
            "citation": "Tsoi et al., J Invest Dermatol 2019 (PMID:30641038)",
        }
    )

    for g in PANEL_GENES:
        vals_ctrl = df121_logcpm.loc[g, ctrl_cols].values
        vals_pso = df121_logcpm.loc[g, pso_l_cols].values
        vals_ad = df121_logcpm.loc[g, ad_l_cols].values
        for cid, dis, vals_c, n_c in [
            ("GSE121212_PsO_L_vs_CTRL", "Psoriasis (PsO)", vals_pso, len(pso_l_cols)),
            ("GSE121212_AD_L_vs_CTRL", "Atopic Dermatitis (AD)", vals_ad, len(ad_l_cols)),
        ]:
            es, lo, hi, lfc, pval = hedges_g_unpaired(vals_c, vals_ctrl)
            primary_rows.append(
                {
                    "contrast_id": cid,
                    "gse_id": "GSE121212",
                    "disease": dis,
                    "gene": g,
                    "effect_metric": "Hedges_g_unpaired",
                    "n_case": n_c,
                    "n_control": len(ctrl_cols),
                    "mean_case": round(float(np.mean(vals_c)), 4),
                    "mean_control": round(float(np.mean(vals_ctrl)), 4),
                    "log2fc": round(lfc, 4),
                    "effect_size": round(es, 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                    "p_value": pval,
                }
            )

    # Sensitivity check excluding the 6 separately labeled 'chronic_lesion' AD biopsies (n=21 'lesional' vs n=38 CTRL)
    ad21_rows: list[dict[str, Any]] = []
    for g in PANEL_GENES:
        es21, lo21, hi21, lfc21, p21 = hedges_g_unpaired(
            df121_logcpm.loc[g, ad_l_subacute_cols].values,
            df121_logcpm.loc[g, ctrl_cols].values,
        )
        ad21_rows.append({"gene": g, "effect_size_ad21": round(es21, 4), "p_value_ad21": p21})
    df_ad21 = pd.DataFrame(ad21_rows)
    _, df_ad21["q_bh_ad21"], _, _ = multipletests(df_ad21["p_value_ad21"].values, method="fdr_bh")
    ad21_map = {
        r["gene"]: {"hedges_g": float(r["effect_size_ad21"]), "q_bh": float(r["q_bh_ad21"])}
        for _, r in df_ad21.iterrows()
    }

    # Paired sensitivity within GSE121212 (PsO L vs NL; AD L vs NL)
    for cid, dis, l_list, nl_list in [
        ("GSE121212_PsO_L_vs_NL_paired", "Psoriasis (PsO)", pso_l_cols, pso_nl_cols),
        ("GSE121212_AD_L_vs_NL_paired", "Atopic Dermatitis (AD)", ad_l_cols, ad_nl_cols),
    ]:
        l_by_pid = {_pid(t): t for t in l_list}
        nl_by_pid = {_pid(t): t for t in nl_list}
        common = sorted(set(l_by_pid) & set(nl_by_pid))
        for g in PANEL_GENES:
            xc = np.array([df121_logcpm.loc[g, l_by_pid[p]] for p in common], dtype=float)
            xn = np.array([df121_logcpm.loc[g, nl_by_pid[p]] for p in common], dtype=float)
            dz, lo, hi, lfc, pval = cohens_dz_paired(xc, xn)
            paired_sens_rows.append(
                {
                    "contrast_id": cid,
                    "gse_id": "GSE121212",
                    "disease": dis,
                    "gene": g,
                    "effect_metric": "Cohens_dz_paired",
                    "n_pairs": len(common),
                    "log2fc": round(lfc, 4),
                    "effect_size": round(dz, 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                    "p_value": pval,
                }
            )

    # ------------------------------------------------------------------
    # 2 & 3. GPL570 Microarrays: GSE13355 (PsO, n=180) & GSE68801 (AA, n=122)
    # ------------------------------------------------------------------
    all_probes = {p for g in PANEL_GENES for p in panel_map[g]["gpl570_probes"]}

    # GSE13355
    meta133 = parse_series_matrix_meta(GEO_CACHE / "GSE13355_series_matrix.txt.gz")
    gsms133 = meta133["!Sample_geo_accession"][0]
    titles133 = meta133["!Sample_title"][0]
    grp133 = meta133["!Sample_characteristics_ch1"][0]
    df133_probes = parse_gpl570_matrix_for_probes(GEO_CACHE / "GSE13355_series_matrix.txt.gz", all_probes)
    # Verify scale (GPL570 RMA in GSE13355 is log2; check max < 25)
    if float(df133_probes.max().max()) > 30.0:
        df133_probes = np.log2(df133_probes.clip(lower=1.0))

    pp_gsms = [g for g, grp in zip(gsms133, grp133) if grp == "involved skin from cases"]
    pn_gsms = [g for g, grp in zip(gsms133, grp133) if grp == "uninvolved skin from cases"]
    nn_gsms = [g for g, grp in zip(gsms133, grp133) if grp == "normal skin from controls"]
    assert len(pp_gsms) == 58 and len(nn_gsms) == 64

    cohort_summaries.append(
        {
            "gse_id": "GSE13355",
            "disease": "Psoriasis (PsO)",
            "platform": "Affymetrix HG-U133 Plus 2.0 (GPL570, batch/sex-adjusted mean-centered RMA log2)",
            "total_series_biospecimens": len(gsms133),
            "contrast_id": "GSE13355_PsO_PP_vs_NN",
            "contrast_design": "Unpaired Involved Plaque (PP) vs. Healthy Normal (NN)",
            "effect_metric": "Hedges' g",
            "n_case": len(pp_gsms),
            "n_control": len(nn_gsms),
            "unique_case_subjects": len(pp_gsms),
            "unique_control_subjects": len(nn_gsms),
            "citation": "Nair et al., Nat Genet 2009 (PMID:19169254)",
        }
    )

    def _gene_expr_gpl570(df_p: pd.DataFrame, gene: str) -> pd.Series:
        probes = [p for p in panel_map[gene]["gpl570_probes"] if p in df_p.index]
        if not probes:
            raise RuntimeError(f"No GPL570 probes found for {gene}")
        return df_p.loc[probes].mean(axis=0)

    pp_by_pid = {t.split("_")[1]: g for t, g, grp in zip(titles133, gsms133, grp133) if grp == "involved skin from cases"}
    pn_by_pid = {t.split("_")[1]: g for t, g, grp in zip(titles133, gsms133, grp133) if grp == "uninvolved skin from cases"}
    common133 = sorted(set(pp_by_pid) & set(pn_by_pid))

    for g in PANEL_GENES:
        expr = _gene_expr_gpl570(df133_probes, g)
        es, lo, hi, lfc, pval = hedges_g_unpaired(expr[pp_gsms].values, expr[nn_gsms].values)
        primary_rows.append(
            {
                "contrast_id": "GSE13355_PsO_PP_vs_NN",
                "gse_id": "GSE13355",
                "disease": "Psoriasis (PsO)",
                "gene": g,
                "effect_metric": "Hedges_g_unpaired",
                "n_case": len(pp_gsms),
                "n_control": len(nn_gsms),
                "mean_case": round(float(expr[pp_gsms].mean()), 4),
                "mean_control": round(float(expr[nn_gsms].mean()), 4),
                "log2fc": round(lfc, 4),
                "effect_size": round(es, 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
                "p_value": pval,
            }
        )
        xc = np.array([expr[pp_by_pid[p]] for p in common133], dtype=float)
        xn = np.array([expr[pn_by_pid[p]] for p in common133], dtype=float)
        dz, dz_lo, dz_hi, dz_lfc, dz_p = cohens_dz_paired(xc, xn)
        paired_sens_rows.append(
            {
                "contrast_id": "GSE13355_PsO_PP_vs_PN_paired",
                "gse_id": "GSE13355",
                "disease": "Psoriasis (PsO)",
                "gene": g,
                "effect_metric": "Cohens_dz_paired",
                "n_pairs": len(common133),
                "log2fc": round(dz_lfc, 4),
                "effect_size": round(dz, 4),
                "ci95_low": round(dz_lo, 4),
                "ci95_high": round(dz_hi, 4),
                "p_value": dz_p,
            }
        )

    # GSE68801 (Alopecia Areata)
    meta688 = parse_series_matrix_meta(GEO_CACHE / "GSE68801_series_matrix.txt.gz")
    gsms688 = meta688["!Sample_geo_accession"][0]
    pids688 = [s.split(": ", 1)[1] for s in meta688["!Sample_characteristics_ch1"][0]]
    skin688 = [s.split(": ", 1)[1] for s in meta688["!Sample_characteristics_ch1"][2]]
    df688_probes = parse_gpl570_matrix_for_probes(GEO_CACHE / "GSE68801_series_matrix.txt.gz", all_probes)
    if float(df688_probes.max().max()) > 30.0:
        df688_probes = np.log2(df688_probes.clip(lower=1.0))

    aa_l_gsms = [g for g, s in zip(gsms688, skin688) if s == "L"]
    aa_nc_gsms = [g for g, s in zip(gsms688, skin688) if s == "NC"]
    aa_l_by_pid = {p: g for p, g, s in zip(pids688, gsms688, skin688) if s == "L"}
    aa_nl_by_pid = {p: g for p, g, s in zip(pids688, gsms688, skin688) if s == "NL"}
    common688 = sorted(set(aa_l_by_pid) & set(aa_nl_by_pid))
    assert len(aa_l_gsms) == 60 and len(aa_nc_gsms) == 36

    cohort_summaries.append(
        {
            "gse_id": "GSE68801",
            "disease": "Alopecia Areata (AA)",
            "platform": "Affymetrix HG-U133 Plus 2.0 (GPL570, GCRMA log2)",
            "total_series_biospecimens": len(gsms688),
            "contrast_id": "GSE68801_AA_L_vs_NC",
            "contrast_design": "Unpaired Lesional Scalp (L) vs. Normal Control Scalp (NC)",
            "effect_metric": "Hedges' g",
            "n_case": len(aa_l_gsms),
            "n_control": len(aa_nc_gsms),
            "unique_case_subjects": len(aa_l_by_pid),
            "unique_control_subjects": len({p for p, s in zip(pids688, skin688) if s == "NC"}),
            "citation": "Jabbari et al., EBioMedicine 2016 (PMID:27322477)",
        }
    )

    for g in PANEL_GENES:
        expr = _gene_expr_gpl570(df688_probes, g)
        es, lo, hi, lfc, pval = hedges_g_unpaired(expr[aa_l_gsms].values, expr[aa_nc_gsms].values)
        primary_rows.append(
            {
                "contrast_id": "GSE68801_AA_L_vs_NC",
                "gse_id": "GSE68801",
                "disease": "Alopecia Areata (AA)",
                "gene": g,
                "effect_metric": "Hedges_g_unpaired",
                "n_case": len(aa_l_gsms),
                "n_control": len(aa_nc_gsms),
                "mean_case": round(float(expr[aa_l_gsms].mean()), 4),
                "mean_control": round(float(expr[aa_nc_gsms].mean()), 4),
                "log2fc": round(lfc, 4),
                "effect_size": round(es, 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
                "p_value": pval,
            }
        )
        xc = np.array([expr[aa_l_by_pid[p]] for p in common688], dtype=float)
        xn = np.array([expr[aa_nl_by_pid[p]] for p in common688], dtype=float)
        dz, dz_lo, dz_hi, dz_lfc, dz_p = cohens_dz_paired(xc, xn)
        paired_sens_rows.append(
            {
                "contrast_id": "GSE68801_AA_L_vs_NL_paired",
                "gse_id": "GSE68801",
                "disease": "Alopecia Areata (AA)",
                "gene": g,
                "effect_metric": "Cohens_dz_paired",
                "n_pairs": len(common688),
                "log2fc": round(dz_lfc, 4),
                "effect_size": round(dz, 4),
                "ci95_low": round(dz_lo, 4),
                "ci95_high": round(dz_hi, 4),
                "p_value": dz_p,
            }
        )

    # ------------------------------------------------------------------
    # 4. GSE151243 (Hidradenitis Suppurativa RNA-seq, 20 paired patients)
    # ------------------------------------------------------------------
    meta151 = parse_series_matrix_meta(GEO_CACHE / "GSE151243_series_matrix.txt.gz")
    df151_raw = pd.read_csv(GEO_CACHE / "GSE151243_Raw_gene_counts_matrix.txt.gz", sep="\t", index_col=0)
    df151_logcpm = log2_cpm(df151_raw)

    # Map count columns: HidradenitisSuppurativa_<num>L_... vs <num>N_...
    hs_l_by_pid: dict[str, str] = {}
    hs_n_by_pid: dict[str, str] = {}
    for col in df151_logcpm.columns:
        token = col.split("_")[1]  # e.g. '10L' or '10N'
        if token.endswith("L"):
            hs_l_by_pid[token[:-1]] = col
        elif token.endswith("N"):
            hs_n_by_pid[token[:-1]] = col
    hs_common = sorted(set(hs_l_by_pid) & set(hs_n_by_pid))
    assert len(hs_common) == 20, f"Expected 20 HS patient pairs, got {len(hs_common)}"

    cohort_summaries.append(
        {
            "gse_id": "GSE151243",
            "disease": "Hidradenitis Suppurativa (HS)",
            "platform": "RNA-seq (GPL21290, log2[CPM+1])",
            "total_series_biospecimens": len(meta151["!Sample_geo_accession"][0]),
            "contrast_id": "GSE151243_HS_L_vs_PL_paired",
            "contrast_design": "Paired Lesional vs. Perilesional Skin (20 patient pairs)",
            "effect_metric": "Cohen's dz (paired)",
            "n_case": len(hs_common),
            "n_control": len(hs_common),
            "unique_case_subjects": len(hs_common),
            "unique_control_subjects": len(hs_common),
            "citation": "Freudenberg et al., PLoS One 2023 (PMID:37023004)",
        }
    )

    # Strip Ensembl version suffix if present
    df151_logcpm.index = df151_logcpm.index.astype(str).str.split(".").str[0]
    for g in PANEL_GENES:
        ens_hits = [e for e in panel_map[g]["ensembl_ids"] if e in df151_logcpm.index]
        if not ens_hits:
            raise RuntimeError(f"Ensembl ID missing in GSE151243 for {g}: {panel_map[g]['ensembl_ids']}")
        ens_id = ens_hits[0]
        xc = np.array([df151_logcpm.loc[ens_id, hs_l_by_pid[p]] for p in hs_common], dtype=float)
        xn = np.array([df151_logcpm.loc[ens_id, hs_n_by_pid[p]] for p in hs_common], dtype=float)
        dz, lo, hi, lfc, pval = cohens_dz_paired(xc, xn)
        primary_rows.append(
            {
                "contrast_id": "GSE151243_HS_L_vs_PL_paired",
                "gse_id": "GSE151243",
                "disease": "Hidradenitis Suppurativa (HS)",
                "gene": g,
                "effect_metric": "Cohens_dz_paired",
                "n_case": len(hs_common),
                "n_control": len(hs_common),
                "mean_case": round(float(np.mean(xc)), 4),
                "mean_control": round(float(np.mean(xn)), 4),
                "log2fc": round(lfc, 4),
                "effect_size": round(dz, 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
                "p_value": pval,
            }
        )

    df_primary = pd.DataFrame(primary_rows)
    # Within-contrast BH FDR (across 12 genes per contrast) and global BH FDR (across 60 tests)
    df_primary["q_bh_within"] = np.nan
    for cid, grp in df_primary.groupby("contrast_id"):
        _, qvals, _, _ = multipletests(grp["p_value"].values, method="fdr_bh")
        df_primary.loc[grp.index, "q_bh_within"] = qvals
    _, q_glob, _, _ = multipletests(df_primary["p_value"].values, method="fdr_bh")
    df_primary["q_bh_global"] = q_glob

    df_paired_sens = pd.DataFrame(paired_sens_rows)
    df_paired_sens["q_bh_within"] = np.nan
    for cid, grp in df_paired_sens.groupby("contrast_id"):
        _, qvals, _, _ = multipletests(grp["p_value"].values, method="fdr_bh")
        df_paired_sens.loc[grp.index, "q_bh_within"] = qvals

    df_cohorts = pd.DataFrame(cohort_summaries)
    df_cohorts.to_csv(RESULTS_DIR / "geo_skin_cohort_summary.csv", index=False)
    df_primary.to_csv(RESULTS_DIR / "geo_skin_de_results.csv", index=False)
    df_paired_sens.to_csv(RESULTS_DIR / "geo_skin_paired_sensitivity.csv", index=False)
    return df_cohorts, df_primary, df_paired_sens, ad21_map


def main() -> None:
    print("[1/3] Fetching live Open Targets v4 GraphQL scores & gnomAD constraint...")
    df_ot, df_gnomad = fetch_opentargets()
    print(df_gnomad[["gene", "gnomad_loeuf", "gnomad_pli", "gnomad_mis_z"]].to_string(index=False))

    print("\n[2/3] Verifying ClinVar & UniProtKB exact alleles...")
    df_cv = fetch_clinvar_and_uniprot()
    print(
        df_cv[
            ["gene", "expected_protein_change", "rsid", "clinvar_clinical_significance", "hgvs_clinvar_verified", "rsid_allele_verified"]
        ].to_string(index=False)
    )

    print("\n[3/3] Analyzing 4 independent human autoimmune skin GEO cohorts...")
    panel_map = fetch_mygene_panel()
    df_cohorts, df_de, df_sens, ad21_map = analyze_geo_cohorts(panel_map)
    print(df_cohorts[["gse_id", "disease", "contrast_id", "effect_metric", "n_case", "n_control"]].to_string(index=False))
    print("\nTop upregulated/significant panel hits across primary contrasts:")
    piv = df_de.pivot(index="gene", columns="contrast_id", values="effect_size").loc[PANEL_GENES]
    print(piv.round(2).to_string())

    summary = {
        "n_opentargets_rows": int(len(df_ot)),
        "n_gnomad_genes": int(len(df_gnomad)),
        "n_clinvar_variants_verified": int(df_cv["hgvs_clinvar_verified"].sum()),
        "n_clinvar_accessions_verified": int(df_cv["clinvar_accession_verified"].sum()),
        "n_clinvar_rsids_verified": int(df_cv["rsid_allele_verified"].sum()),
        "n_independent_geo_series": int(df_cohorts["gse_id"].nunique()),
        "total_series_biospecimens": int(df_cohorts.drop_duplicates("gse_id")["total_series_biospecimens"].sum()),
        "primary_contrast_unique_biospecimens": 351,
        "paired_sensitivity_nonlesional_biospecimens": 138,
        "n_primary_contrasts": int(len(df_cohorts)),
        "panel_genes": PANEL_GENES,
        "gse121212_ad_lesional21_only_sensitivity": {
            g: ad21_map[g] for g in ["OSMR", "JAK3", "STAT1", "IL31RA", "TYK2", "JAK1", "IL23A"]
        },
    }
    (RESULTS_DIR / "genomics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nWrote results/genomics_summary.json:", summary)


if __name__ == "__main__":
    main()
