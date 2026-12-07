#!/usr/bin/env python3
"""Script 02: Untruncated 2026 FDA Labels (OpenFDA + DailyMed SPL XML v2),
Calendar-Restricted Strictly Disjoint Indication-Stratified FAERS Forensics,
and Label-Anchored Exact Two-Sided Fisher DDI Co-Reporting Audit.

Outputs (tracked under results/):
  - results/fda_2026_labels_audit.csv
  - results/fda_2026_label_ddi_excerpts.json
  - results/faers_stratum_summary.csv
  - results/faers_head_to_head_endpoints.csv
  - results/faers_sensitivity_audit.csv
  - results/faers_pso_vs_psa_substratification.csv
  - results/faers_duration_summary.csv
  - results/faers_ddi_forensics.csv
  - results/faers_summary.json
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "openfda"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "JAK1-TYK2-Allosteric-Selectivity-Atlas/1.0"


# =============================================================================
# Hardened OpenFDA HTTP / Pagination / Statistics Primitives (unit-tested!)
# =============================================================================

def _validate_openfda_payload(payload: Any, url: str, require_meta_results: bool = True) -> dict[str, Any]:
    """Strictly validate an OpenFDA JSON response object."""
    if not isinstance(payload, dict):
        raise RuntimeError(f"OpenFDA returned non-dict payload ({type(payload).__name__}) for {url}")
    if "error" in payload:
        raise RuntimeError(f"OpenFDA payload contains error object for {url}: {payload['error']}")
    if require_meta_results and "count=" not in url:
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise RuntimeError(f"OpenFDA payload missing dict 'meta' for {url}")
        meta_results = meta.get("results")
        if not isinstance(meta_results, dict):
            raise RuntimeError(f"OpenFDA payload missing dict 'meta.results' for {url}")
        total = meta_results.get("total")
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise RuntimeError(
                f"OpenFDA payload has invalid meta.results.total ({total!r}, type={type(total).__name__}) for {url}"
            )
    results = payload.get("results")
    if not isinstance(results, list):
        raise RuntimeError(
            f"OpenFDA payload missing list 'results' ({type(results).__name__}) for {url}"
        )
    if require_meta_results and "count=" not in url:
        total_val = payload["meta"]["results"]["total"]
        if total_val == 0 and len(results) > 0:
            raise RuntimeError(
                f"OpenFDA inconsistent payload: meta.results.total=0 with {len(results)} non-empty results for {url}"
            )
    return payload


def fetch_json(
    url: str,
    cache_dir: Path | None = None,
    retries: int = 4,
    timeout: int = 35,
    min_sleep_s: float = 0.25,
    require_meta_results: bool = True,
) -> dict[str, Any]:
    """Hardened OpenFDA JSON fetcher.

    Semantics:
    - Strictly checks HTTP status 404 BEFORE inspecting JSON error body.
    - ONLY HTTP 404 with error.code == 'NOT_FOUND' and 'no matches found' in message -> total=0 empty payload.
    - HTTP 404 with ENDPOINT_NOT_FOUND or unparseable body -> RuntimeError.
    - HTTP 503 with NOT_FOUND body -> retried and raises RuntimeError if exhausted (NEVER treated as 0!).
    - Validates dict payload, dict meta/meta.results, non-bool non-negative int total, list results.
    """
    cfile: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cfile = cache_dir / f"req_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.json"
        if cfile.exists():
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            return _validate_openfda_payload(cached, url, require_meta_results=require_meta_results)

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        if attempt > 0:
            time.sleep(min(1.5 * (2 ** (attempt - 1)), 12.0))
        elif min_sleep_s > 0:
            time.sleep(min_sleep_s)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                if raw_bytes[:2] == b"\x1f\x8b":
                    raw_bytes = gzip.decompress(raw_bytes)
                raw_txt = raw_bytes.decode("utf-8")
            payload = json.loads(raw_txt)
            validated = _validate_openfda_payload(payload, url, require_meta_results=require_meta_results)
            if cfile is not None:
                cfile.write_text(json.dumps(validated), encoding="utf-8")
            return validated
        except urllib.error.HTTPError as exc:
            raw_err = exc.read() if getattr(exc, "fp", None) is not None else b""
            if raw_err[:2] == b"\x1f\x8b":
                raw_err = gzip.decompress(raw_err)
            raw = raw_err.decode("utf-8", errors="replace")
            if exc.code == 404:
                try:
                    parsed = json.loads(raw)
                except Exception as parse_exc:
                    raise RuntimeError(f"OpenFDA HTTP 404 unparseable JSON for {url}: {raw[:200]}") from parse_exc
                if not isinstance(parsed, dict) or not isinstance(parsed.get("error"), dict):
                    raise RuntimeError(f"OpenFDA HTTP 404 malformed error object for {url}: {raw[:200]}")
                err_code = str(parsed["error"].get("code", "")).upper()
                err_msg = str(parsed["error"].get("message", ""))
                if err_code == "NOT_FOUND" and "no matches found" in err_msg.lower():
                    empty: dict[str, Any] = {
                        "meta": {"results": {"total": 0}},
                        "results": [],
                        "_openfda_not_found": True,
                    }
                    if cfile is not None:
                        cfile.write_text(json.dumps(empty), encoding="utf-8")
                    return empty
                raise RuntimeError(f"OpenFDA HTTP 404 ({err_code}): {err_msg} [{url}]") from exc
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                last_err = exc
                continue
            raise RuntimeError(f"OpenFDA HTTP {exc.code} for {url}: {raw[:200]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries:
                last_err = exc
                continue
            raise RuntimeError(f"OpenFDA request failed after {retries + 1} attempts for {url}: {exc}") from exc

    raise RuntimeError(f"OpenFDA exhausted retries for {url}: {last_err}")


def fetch_all_records(
    base_url: str,
    cache_file: Path | None = None,
    page_size: int = 1000,
    max_records: int = 25000,
    retries: int = 4,
    timeout: int = 40,
    min_sleep_s: float = 0.25,
    record_projector: Any | None = None,
) -> list[dict[str, Any]]:
    """Fetch ALL records matching an OpenFDA query without silent truncation.

    Never writes cache_file unless len(records) == meta.results.total, meta.results.total remains constant
    across pages, and zero duplicate safetyreportids occur across pages.
    Raises RuntimeError on pagination truncation, invalid/bool/changing total, duplicate safetyreportids,
    total==0 with non-empty results, or exceeding max_records.
    Optional record_projector shrinks each record per page to avoid multi-GB RAM bloat from openfda NDC arrays.
    """
    if cache_file is not None and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and isinstance(cached.get("records"), list):
            exp = cached.get("expected_total")
            if not isinstance(exp, bool) and isinstance(exp, int) and exp >= 0 and exp == len(cached["records"]):
                c_recs = cached["records"]
                c_sids = [str(r.get("safetyreportid", "")).strip() for r in c_recs if isinstance(r, dict) and str(r.get("safetyreportid", "")).strip()]
                if len(c_sids) == len(set(c_sids)):
                    return c_recs

    sep = "&" if "?" in base_url else "?"
    first_url = f"{base_url}{sep}limit={page_size}&skip=0"
    first_page = fetch_json(
        first_url,
        cache_dir=None,
        retries=retries,
        timeout=timeout,
        min_sleep_s=min_sleep_s,
        require_meta_results=True,
    )
    total = int(first_page["meta"]["results"]["total"])
    if total == 0:
        if first_page["results"]:
            raise RuntimeError(f"OpenFDA inconsistent payload: meta.results.total=0 with non-empty results for {base_url}")
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"expected_total": 0, "records": []}), encoding="utf-8")
        return []
    if total > max_records:
        raise RuntimeError(f"OpenFDA total={total} exceeds max_records={max_records} for {base_url}")

    proj = record_projector if record_projector is not None else (lambda r: r)
    seen_sids: set[str] = set()
    records: list[dict[str, Any]] = []
    for raw_r in first_page["results"]:
        sid = str(raw_r.get("safetyreportid", "")).strip() if isinstance(raw_r, dict) else ""
        if sid:
            if sid in seen_sids:
                raise RuntimeError(f"OpenFDA pagination returned duplicate safetyreportid {sid!r} on page 1 for {base_url}")
            seen_sids.add(sid)
        records.append(proj(raw_r))

    skip = len(records)
    while skip < total:
        if not first_page["results"]:
            raise RuntimeError(f"OpenFDA pagination stalled at 0/{total} for {base_url}")
        page_url = f"{base_url}{sep}limit={page_size}&skip={skip}"
        page = fetch_json(
            page_url,
            cache_dir=None,
            retries=retries,
            timeout=timeout,
            min_sleep_s=min_sleep_s,
            require_meta_results=True,
        )
        page_total = int(page["meta"]["results"]["total"])
        if page_total != total:
            raise RuntimeError(
                f"OpenFDA meta.results.total changed mid-pagination ({total} -> {page_total}) at skip={skip} for {base_url}"
            )
        batch = page["results"]
        if not batch:
            raise RuntimeError(
                f"OpenFDA pagination truncated: received {len(records)} of expected {total} records for {base_url}"
            )
        for raw_r in batch:
            sid = str(raw_r.get("safetyreportid", "")).strip() if isinstance(raw_r, dict) else ""
            if sid:
                if sid in seen_sids:
                    raise RuntimeError(
                        f"OpenFDA pagination returned duplicate safetyreportid {sid!r} at skip={skip} for {base_url}"
                    )
                seen_sids.add(sid)
            records.append(proj(raw_r))
        skip = len(records)

    if len(records) != total:
        raise RuntimeError(
            f"OpenFDA pagination count mismatch: received {len(records)} vs meta.results.total={total} for {base_url}"
        )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"expected_total": total, "records": records}), encoding="utf-8")
    return records


def safe_fisher_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact two-sided Fisher test + OR + 95% CI + proportion ratio with 0/0->NaN & HA guards."""
    for v in (a, b, c, d):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0:
            raise ValueError(f"Invalid 2x2 cell count: {v!r}")
    a, b, c, d = int(a), int(b), int(c), int(d)
    n1 = a + b
    n2 = c + d

    p1 = (a / n1) if n1 > 0 else float("nan")
    p2 = (c / n2) if n2 > 0 else float("nan")

    if n1 == 0 or n2 == 0:
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": float("nan"),
            "or_raw": float("nan"),
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "or_method": "undefined_zero_margin",
            "fisher_p": float("nan"),
        }

    _, fisher_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")

    # Proportion ratio guard
    if a == 0 and c == 0:
        pr = float("nan")
    elif a == 0 and c > 0:
        pr = 0.0
    elif c == 0 and a > 0:
        pr = float("inf")
    else:
        pr = p1 / p2

    # Odds ratio + 95% CI guard
    if (a == 0 and c == 0) or (b == 0 and d == 0):
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": pr,
            "or_raw": float("nan"),
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "or_method": "undefined_zero_margin",
            "fisher_p": float(fisher_p),
        }

    if a > 0 and b > 0 and c > 0 and d > 0:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
        hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": pr,
            "or_raw": or_val,
            "or_reported": or_val,
            "ci95_low": lo,
            "ci95_high": hi,
            "or_method": "sample_or_log_wald_ci_exact_fisher_p",
            "fisher_p": float(fisher_p),
        }

    # Continuity-corrected Haldane-Anscombe (explicitly tagged!)
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ha = (aa * dd) / (bb * cc)
    se_ha = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo_ha = math.exp(math.log(or_ha) - 1.959963984540054 * se_ha)
    hi_ha = math.exp(math.log(or_ha) + 1.959963984540054 * se_ha)

    if a == 0 and c > 0:
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": pr,
            "or_raw": 0.0,
            "or_reported": or_ha,
            "ci95_low": lo_ha,
            "ci95_high": hi_ha,
            "or_method": "OR_HA_zero_exposed",
            "fisher_p": float(fisher_p),
        }
    return {
        "p1": p1,
        "p2": p2,
        "proportion_ratio": pr,
        "or_raw": float("inf") if (c == 0 or b == 0) else (a * d) / (b * c),
        "or_reported": or_ha,
        "ci95_low": lo_ha,
        "ci95_high": hi_ha,
        "or_method": "OR_HA_continuity_corrected",
        "fisher_p": float(fisher_p),
    }


# =============================================================================
# Part 1: Full Untruncated 2026 FDA Labels (OpenFDA + DailyMed SPL XML v2)
# =============================================================================

SIX_DRUGS = [
    {
        "brand": "SOTYKTU",
        "generic": "DEUCRAVACITINIB",
        "mechanism_class": "Allosteric TYK2 JH2",
        "dailymed_setid_fallback": "ff4d7258-5068-4cdf-9692-8cae04c3198e",
    },
    {
        "brand": "RINVOQ",
        "generic": "UPADACITINIB",
        "mechanism_class": "Selective JAK1 JH1",
        "dailymed_setid_fallback": "2966aec7-2ef0-923c-d8ff-fe1a957bf095",
    },
    {
        "brand": "CIBINQO",
        "generic": "ABROCITINIB",
        "mechanism_class": "Selective JAK1 JH1",
        "dailymed_setid_fallback": "16c12a56-4550-414b-ac9d-b785b41fea6b",
    },
    {
        "brand": "LITFULO",
        "generic": "RITLECITINIB",
        "mechanism_class": "Covalent JAK3/TEC JH1",
        "dailymed_setid_fallback": "1882f799-61b0-4813-965a-4910c4ae419c",
    },
    {
        "brand": "OLUMIANT",
        "generic": "BARICITINIB",
        "mechanism_class": "JAK1/JAK2 JH1",
        "dailymed_setid_fallback": "866e9f35-9035-4581-a4b1-75a621ab55cf",
    },
    {
        "brand": "XELJANZ",
        "generic": "TOFACITINIB",
        "mechanism_class": "Pan-JAK JH1",
        "dailymed_setid_fallback": "cf74ba2f-afc5-4baa-8594-979c889a5831",
    },
]


def _fetch_text_cached(url: str, fname: str) -> str:
    cfile = CACHE_DIR / fname
    if cfile.exists():
        return cfile.read_text(encoding="utf-8")
    time.sleep(0.25)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=40) as resp:
        txt = resp.read().decode("utf-8", errors="replace")
    cfile.write_text(txt, encoding="utf-8")
    return txt


def _parse_dailymed_spl(setid: str, brand: str) -> dict[str, Any]:
    xml_txt = _fetch_text_cached(
        f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml",
        f"dailymed_spl_{brand}_{setid}.xml",
    )
    root = ET.fromstring(xml_txt)
    ns = {"hl7": "urn:hl7-org:v3"}
    eff_el = root.find("hl7:effectiveTime", ns)
    eff_time = eff_el.attrib.get("value", "") if eff_el is not None else ""

    sections: dict[str, list[str]] = {"boxed": [], "sec5": [], "sec7": [], "sec12_3": []}
    for sec in root.findall(".//hl7:section", ns):
        code_el = sec.find("hl7:code", ns)
        c = code_el.attrib.get("code", "") if code_el is not None else ""
        txt = " ".join("".join(sec.itertext()).split())
        if c == "34066-1":
            sections["boxed"].append(txt)
        elif c == "43685-7":
            sections["sec5"].append(txt)
        elif c == "34073-7":
            sections["sec7"].append(txt)
        elif c == "43682-4":
            sections["sec12_3"].append(txt)
    return {
        "effective_time": eff_time,
        "set_id": setid,
        "boxed_text": "\n".join(sections["boxed"]),
        "sec5_text": "\n".join(sections["sec5"]),
        "sec7_text": "\n".join(sections["sec7"]),
        "sec12_3_text": "\n".join(sections["sec12_3"]),
    }


def _fetch_original_fda_approval(brand: str) -> tuple[str, str]:
    q = urllib.parse.quote(f'products.brand_name:"{brand}"', safe=':"')
    payload = fetch_json(
        f"https://api.fda.gov/drug/drugsfda.json?search={q}&limit=5",
        cache_dir=CACHE_DIR,
        require_meta_results=True,
    )
    ndas: list[tuple[str, str]] = []
    for res in payload.get("results", []):
        app = str(res.get("application_number", ""))
        if not app.startswith("NDA"):
            continue
        for sub in res.get("submissions", []):
            if sub.get("submission_type") == "ORIG" and sub.get("submission_status") == "AP":
                d = str(sub.get("submission_status_date", ""))
                if len(d) == 8:
                    ndas.append((d, app))
    if not ndas:
        return ("", "")
    ndas.sort()
    raw_d, app = ndas[0]
    return (f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}", app)


def audit_2026_fda_labels() -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    excerpts: dict[str, Any] = {}

    for item in SIX_DRUGS:
        brand = item["brand"]
        generic = item["generic"]
        orig_date, nda_num = _fetch_original_fda_approval(brand)

        # Query OpenFDA drug/label.json first, then DailyMed SPL XML fallback/enrichment
        q = urllib.parse.quote(f'openfda.brand_name:"{brand}"', safe=':"')
        ofda = fetch_json(
            f"https://api.fda.gov/drug/label.json?search={q}&limit=3",
            cache_dir=CACHE_DIR,
            require_meta_results=True,
        )
        source = "OpenFDA drug/label.json"
        if ofda["meta"]["results"]["total"] > 0:
            rec = ofda["results"][0]
            eff_time = str(rec.get("effective_time", ""))
            set_id = str(rec.get("set_id", item["dailymed_setid_fallback"]))
            boxed_text = "\n".join(rec.get("boxed_warning", []))
            sec5_text = "\n".join(rec.get("warnings_and_cautions", []))
            sec7_text = "\n".join(rec.get("drug_interactions", []))
            sec12_text = "\n".join(rec.get("clinical_pharmacology", []))
            # If Section 7 is absent in OpenFDA (e.g. SOTYKTU), cross-verify untruncated DailyMed SPL XML
            if not sec7_text:
                dm = _parse_dailymed_spl(set_id, brand)
                source = "OpenFDA drug/label.json + DailyMed SPL XML v2"
                if dm["sec7_text"]:
                    sec7_text = dm["sec7_text"]
                if dm["sec12_3_text"]:
                    sec12_text = dm["sec12_3_text"]
        else:
            dm = _parse_dailymed_spl(item["dailymed_setid_fallback"], brand)
            source = "DailyMed SPL XML v2"
            eff_time = dm["effective_time"]
            set_id = dm["set_id"]
            boxed_text = dm["boxed_text"]
            sec5_text = dm["sec5_text"]
            sec7_text = dm["sec7_text"]
            sec12_text = dm["sec12_3_text"]

        # Separate standalone drug-specific Section 5 warnings from SOTYKTU Sec 5.8 class-disclaimer paragraph
        # so MACE and thrombosis flags are consistent (both False for standalone SOTYKTU; class note tracked separately).
        sec5_standalone = re.sub(
            r"5\.\d+\s+Potential Risks Related to JAK Inhibition.*$",
            "",
            sec5_text,
            flags=re.DOTALL,
        )
        sec5_standalone = re.sub(
            r"Potential Risks Related to JAK Inhibition:[^\n•]+",
            "",
            sec5_standalone,
        )

        # Strict word-bounded, case-sensitive regex checks on Boxed Warning + standalone Section 5 + Section 7/12.3
        box_has_serious_inf = bool(re.search(r"\b(?:SERIOUS INFECTIONS|Serious Infections)\b", boxed_text))
        box_has_mortality = bool(re.search(r"\b(?:MORTALITY|Mortality)\b", boxed_text))
        box_has_malignancy = bool(re.search(r"\b(?:MALIGNANC(?:Y|IES)|Malignanc(?:y|ies))\b", boxed_text))
        box_has_mace = bool(re.search(r"\b(?:MAJOR ADVERSE CARDIOVASCULAR EVENTS|Major Adverse Cardiovascular Events|MACE)\b", boxed_text))
        box_has_thrombosis = bool(re.search(r"\b(?:THROMBOSIS|Thrombosis)\b", boxed_text))

        sec5_malignancy = bool(re.search(r"\b(?:Malignanc(?:y|ies)|Lymphoma|lymphoma)\b", sec5_standalone))
        sec5_thrombosis = bool(re.search(r"\b(?:Thrombosis|thrombosis|Thromboembolic|pulmonary embolism|deep venous thrombosis)\b", sec5_standalone))
        sec5_mace = bool(re.search(r"\b(?:Major Adverse Cardiovascular Events|major adverse cardiovascular events|MACE|myocardial infarction)\b", sec5_standalone))
        sec5_cpk_rhabdo = bool(re.search(r"\b(?:Rhabdomyolysis|rhabdomyolysis|Creatine Phosphokinase|CPK|creatine phosphokinase)\b", sec5_standalone))
        sec5_gi_perf = bool(re.search(r"\b(?:Gastrointestinal Perforations?|GI Perforations?|gastrointestinal perforations?)\b", sec5_standalone))
        sec5_cytopenia = bool(
            re.search(
                r"\b(?:Lymphopenia|lymphopenia|Neutropenia|neutropenia|Anemia|anemia|Thrombocytopenia|thrombocytopenia|"
                r"Cytopenia|cytopenia|Hematologic Abnormalities|hematologic abnormalities|ALC|"
                r"decreases in lymphocytes and platelets|lymphocyte|platelet counts?)\b",
                sec5_standalone,
            )
        )
        sec5_herpes_zoster = bool(re.search(r"\b(?:Herpes [Zz]oster|herpes zoster|Viral Reactivation)\b", sec5_standalone))
        sec5_jak_cross_note = bool(re.search(r"\b(?:Potential Risks Related to JAK Inhibition|JAK inhibitor)\b", sec5_text))

        ddi_scope = sec7_text + "\n" + sec12_text
        ddi_cyp3a4_inh = bool(re.search(r"\b(?:Strong CYP3A4 Inhibitors?|strong CYP3A4 inhibitors?)\b", sec7_text))
        ddi_cyp3a4_ind = bool(re.search(r"\b(?:Strong CYP3A4 Inducers?|CYP3A4 Inducers?|strong CYP3A4 inducers?|CYP3A inducers?)\b", sec7_text))
        ddi_cyp2c19_2c9 = bool(re.search(r"\b(?:CYP2C19|CYP2C9)\b", sec7_text))
        ddi_oat3 = bool(re.search(r"\b(?:OAT3|probenecid)\b", sec7_text))
        ddi_antiplatelet = bool(re.search(r"\b(?:Antiplatelet|antiplatelet)\b", sec5_text + "\n" + sec7_text))
        ddi_cyp1a2_sub = bool(re.search(r"\b(?:CYP1A2 [Ss]ubstrates?|CYP1A2)\b", sec7_text))
        sec5_live_vaccines = bool(re.search(r"\b(?:Live [Vv]accines?|live vaccines?)\b", sec5_text + "\n" + sec7_text))

        eff_fmt = f"{eff_time[:4]}-{eff_time[4:6]}-{eff_time[6:8]}" if len(eff_time) == 8 else eff_time
        rows.append(
            {
                "brand": brand,
                "generic": generic,
                "mechanism_class": item["mechanism_class"],
                "nda_number": nda_num,
                "original_fda_approval_date": orig_date,
                "label_source": source,
                "label_set_id": set_id,
                "label_effective_date": eff_fmt,
                "has_boxed_warning": bool(boxed_text.strip()),
                "boxed_5_class_complete": all([box_has_serious_inf, box_has_mortality, box_has_malignancy, box_has_mace, box_has_thrombosis]),
                "boxed_chars": len(boxed_text),
                "sec5_chars": len(sec5_text),
                "sec7_chars": len(sec7_text),
                "sec5_malignancy": sec5_malignancy,
                "sec5_thrombosis": sec5_thrombosis,
                "sec5_mace": sec5_mace,
                "sec5_cpk_rhabdo": sec5_cpk_rhabdo,
                "sec5_gi_perforation": sec5_gi_perf,
                "sec5_cytopenia": sec5_cytopenia,
                "sec5_herpes_zoster": sec5_herpes_zoster,
                "sec5_jak_class_note": sec5_jak_cross_note,
                "sec7_strong_cyp3a4_inh": ddi_cyp3a4_inh,
                "sec7_strong_cyp3a4_ind": ddi_cyp3a4_ind,
                "sec7_cyp2c19_or_2c9": ddi_cyp2c19_2c9,
                "sec7_oat3": ddi_oat3,
                "sec5_or_7_antiplatelet": ddi_antiplatelet,
                "sec7_cyp1a2_substrate": ddi_cyp1a2_sub,
                "sec5_or_7_live_vaccines": sec5_live_vaccines,
            }
        )
        excerpts[brand] = {
            "effective_date": eff_fmt,
            "original_fda_approval_date": orig_date,
            "source": source,
            "set_id": set_id,
            "boxed_warning_excerpt": boxed_text[:1200],
            "sec5_excerpt": sec5_text[:1800],
            "sec7_full": sec7_text,
            "sec12_3_ddi_excerpt": sec12_text[max(0, sec12_text.lower().find("drug interaction")):max(0, sec12_text.lower().find("drug interaction")) + 2000] if "drug interaction" in sec12_text.lower() else sec12_text[:1200],
        }

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fda_2026_labels_audit.csv", index=False)
    (RESULTS_DIR / "fda_2026_label_ddi_excerpts.json").write_text(json.dumps(excerpts, indent=2), encoding="utf-8")
    return df, excerpts


# =============================================================================
# Part 2: Indication-Stratified, Calendar-Restricted, Disjoint FAERS Forensics
# =============================================================================

PURE_PTS: dict[str, set[str]] = {
    "Herpes zoster (PT)": {"HERPES ZOSTER"},
    "Pulmonary embolism (PT)": {"PULMONARY EMBOLISM"},
    "Deep vein thrombosis (PT)": {"DEEP VEIN THROMBOSIS"},
    "Myocardial infarction (PT)": {"MYOCARDIAL INFARCTION"},
    "Acne (PT)": {"ACNE"},
    "Folliculitis (PT)": {"FOLLICULITIS"},
    "Nausea (PT)": {"NAUSEA"},
    "Stomatitis (PT)": {"STOMATITIS"},
    "Aphthous ulcer (PT)": {"APHTHOUS ULCER"},
    "Blood CPK increased (PT)": {"BLOOD CREATINE PHOSPHOKINASE INCREASED"},
    "Conjunctivitis (PT)": {"CONJUNCTIVITIS"},
    "Urticaria (PT)": {"URTICARIA"},
    "Anaemia (PT)": {"ANAEMIA"},
    "Lymphopenia (PT)": {"LYMPHOPENIA"},
    "Neutropenia (PT)": {"NEUTROPENIA"},
    "Pneumonia (PT)": {"PNEUMONIA"},
}

COMPOSITE_CLUSTERS: dict[str, set[str]] = {
    "VTE cluster": {
        "PULMONARY EMBOLISM",
        "DEEP VEIN THROMBOSIS",
        "VENOUS THROMBOSIS",
        "THROMBOSIS",
        "EMBOLISM",
        "PULMONARY THROMBOSIS",
        "PORTAL VEIN THROMBOSIS",
        "CEREBRAL VENOUS SINUS THROMBOSIS",
    },
    "MACE cluster": {
        "MYOCARDIAL INFARCTION",
        "ACUTE MYOCARDIAL INFARCTION",
        "CEREBROVASCULAR ACCIDENT",
        "ISCHAEMIC STROKE",
        "TRANSIENT ISCHAEMIC ATTACK",
        "CARDIAC ARREST",
        "SUDDEN DEATH",
        "CARDIO-RESPIRATORY ARREST",
    },
    "Malignancy cluster": {
        "MALIGNANT NEOPLASM",
        "BASAL CELL CARCINOMA",
        "SQUAMOUS CELL CARCINOMA",
        "SQUAMOUS CELL CARCINOMA OF SKIN",
        "BREAST CANCER",
        "LUNG NEOPLASM MALIGNANT",
        "LYMPHOMA",
        "MALIGNANT MELANOMA",
        "PROSTATE CANCER",
        "COLON CANCER",
        "SKIN CANCER",
        "NON-MELANOMA SKIN CANCER",
    },
    "Serious/opportunistic infection cluster": {
        "HERPES ZOSTER",
        "PNEUMONIA",
        "SEPSIS",
        "TUBERCULOSIS",
        "CELLULITIS",
        "OPPORTUNISTIC INFECTION",
        "HERPES SIMPLEX",
        "OPHTHALMIC HERPES ZOSTER",
        "DISSEMINATED HERPES ZOSTER",
        "ECZEMA HERPETICUM",
        "ORAL HERPES",
    },
    "Cytopenia cluster": {
        "ANAEMIA",
        "LYMPHOPENIA",
        "NEUTROPENIA",
        "THROMBOCYTOPENIA",
        "PANCYTOPENIA",
        "LEUKOPENIA",
        "WHITE BLOOD CELL COUNT DECREASED",
        "HAEMOGLOBIN DECREASED",
        "LYMPHOCYTE COUNT DECREASED",
        "NEUTROPHIL COUNT DECREASED",
    },
    "Acneiform/follicular cluster": {
        "ACNE",
        "FOLLICULITIS",
        "ACNE CYSTIC",
        "DERMATITIS ACNEIFORM",
        "PUSTULE",
    },
    "Oral ulcer/stomatitis cluster": {
        "STOMATITIS",
        "APHTHOUS ULCER",
        "MOUTH ULCERATION",
        "ORAL MUCOSAL ERYTHEMA",
    },
}

INDICATION_SETS = {
    "PsO_PsA": {"PSORIASIS", "PSORIATIC ARTHROPATHY"},
    "AD": {"DERMATITIS ATOPIC", "ECZEMA"},
    "AA": {"ALOPECIA AREATA"},
}


def _dedup_faers_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate FAERS reports by safetyreportid, retaining highest safetyreportversion."""
    best: dict[str, tuple[int, dict[str, Any]]] = {}
    for rec in raw_records:
        sid = str(rec.get("safetyreportid", "")).strip()
        if not sid:
            continue
        ver_raw = str(rec.get("safetyreportversion", "0"))
        ver = int(ver_raw) if ver_raw.isdigit() else 0
        if sid not in best or ver >= best[sid][0]:
            best[sid] = (ver, rec)
    return [v[1] for v in best.values()]


def _drug_entry_matches(drug_obj: dict[str, Any], target_generic: str) -> bool:
    gen_list = [str(g).upper() for g in (drug_obj.get("openfda", {}).get("generic_name") or [])]
    medprod = str(drug_obj.get("medicinalproduct", "")).upper()
    return any(target_generic in g for g in gen_list) or (target_generic in medprod)


def _record_flags(rec: dict[str, Any], target_generic: str, ind_terms: set[str]) -> dict[str, Any]:
    pat = rec.get("patient") or {}
    drugs = pat.get("drug") or []
    report_ind_hit = False
    entry_ind_hit = False
    entry_suspect_ind_hit = False
    suspect_any = False
    report_ind_set: set[str] = set()
    entry_ind_set: set[str] = set()
    entry_suspect_ind_set: set[str] = set()
    all_generics: set[str] = set()
    start_dates: list[str] = []
    end_dates: list[str] = []

    for d in drugs:
        ind = str(d.get("drugindication", "")).upper().strip()
        if ind in ind_terms:
            report_ind_hit = True
            report_ind_set.add(ind)
        for g in (d.get("openfda", {}).get("generic_name") or []):
            all_generics.add(str(g).upper())
        if _drug_entry_matches(d, target_generic):
            char = str(d.get("drugcharacterization", "")).strip()
            if char == "1":
                suspect_any = True
            if ind in ind_terms:
                entry_ind_hit = True
                entry_ind_set.add(ind)
                if char == "1":
                    entry_suspect_ind_hit = True
                    entry_suspect_ind_set.add(ind)
            sd = str(d.get("drugstartdate", "")).strip()
            ed = str(d.get("drugenddate", "")).strip()
            if len(sd) == 8 and sd.isdigit():
                start_dates.append(sd)
            if len(ed) == 8 and ed.isdigit():
                end_dates.append(ed)

    pts = {
        str(rx.get("reactionmeddrapt", "")).upper().strip()
        for rx in (pat.get("reaction") or [])
        if rx.get("reactionmeddrapt")
    }
    recv = str(rec.get("receivedate", "")).strip()
    is_serious = str(rec.get("serious", "")).strip() == "1"
    is_death = str(rec.get("seriousnessdeath", "")).strip() == "1"
    country = str(rec.get("occurcountry") or rec.get("primarysourcecountry") or "").upper().strip()
    age = str(pat.get("patientonsetage", "")).strip()
    sex = str(pat.get("patientsex", "")).strip()

    # Compute start-to-stop/receipt duration (0 <= days <= 3650)
    dur_days: int | None = None
    if start_dates:
        s_str = min(start_dates)
        e_str = max(end_dates) if end_dates else (recv if len(recv) == 8 and recv.isdigit() else "")
        if e_str:
            try:
                d_start = dt.date(int(s_str[:4]), int(s_str[4:6]), int(s_str[6:8]))
                d_end = dt.date(int(e_str[:4]), int(e_str[4:6]), int(e_str[6:8]))
                delta = (d_end - d_start).days
                if 0 <= delta <= 3650:
                    dur_days = delta
            except ValueError:
                dur_days = None

    return {
        "sid": str(rec.get("safetyreportid", "")),
        "receivedate": recv,
        "is_serious": is_serious,
        "is_death": is_death,
        "country": country,
        "age": age,
        "sex": sex,
        "report_ind_hit": report_ind_hit,
        "entry_ind_hit": entry_ind_hit,
        "entry_suspect_ind_hit": entry_suspect_ind_hit,
        "report_ind_set": report_ind_set,
        "entry_ind_set": entry_ind_set,
        "entry_suspect_ind_set": entry_suspect_ind_set,
        "suspect_any": suspect_any,
        "all_generics": all_generics,
        "pts": pts,
        "duration_days": dur_days,
    }


STRATUM_WINDOWS = {
    "PsO_PsA": ("20220909", "20261231"),
    "AD": ("20220114", "20261231"),
    "AA": ("20230623", "20261231"),
}


def _project_lean_faers_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Retain exact fields needed for deduplication, seriousness/mortality, demographics, indication/suspect attribution, dosage form/route, reactions, and duration."""
    pat = rec.get("patient") or {}
    lean_drugs = []
    for d in (pat.get("drug") or []):
        lean_drugs.append(
            {
                "drugindication": d.get("drugindication", ""),
                "drugcharacterization": d.get("drugcharacterization", ""),
                "medicinalproduct": d.get("medicinalproduct", ""),
                "drugdosageform": d.get("drugdosageform", ""),
                "drugadministrationroute": d.get("drugadministrationroute", ""),
                "drugstartdate": d.get("drugstartdate", ""),
                "drugenddate": d.get("drugenddate", ""),
                "openfda": {"generic_name": (d.get("openfda") or {}).get("generic_name") or []},
            }
        )
    lean_rx = [{"reactionmeddrapt": rx.get("reactionmeddrapt", "")} for rx in (pat.get("reaction") or [])]
    return {
        "safetyreportid": rec.get("safetyreportid", ""),
        "safetyreportversion": rec.get("safetyreportversion", "0"),
        "receivedate": rec.get("receivedate", ""),
        "serious": rec.get("serious", ""),
        "seriousnessdeath": rec.get("seriousnessdeath", ""),
        "seriousnesshospitalization": rec.get("seriousnesshospitalization", ""),
        "seriousnesslifethreatening": rec.get("seriousnesslifethreatening", ""),
        "primarysourcecountry": rec.get("primarysourcecountry", ""),
        "occurcountry": rec.get("occurcountry", ""),
        "patient": {
            "patientonsetage": pat.get("patientonsetage", ""),
            "patientsex": pat.get("patientsex", ""),
            "drug": lean_drugs,
            "reaction": lean_rx,
        },
    }


def _fetch_exact_sids_via_count(base_no_date_q: str, w0: str, w1: str) -> set[str]:
    """Fetch 100% of matching safetyreportids via OpenFDA count=safetyreportid.exact&limit=1000
    with automatic date-window bisection whenever a window has >= 950 matches, mathematically
    verifying exact completeness against meta.results.total without downloading multi-GB drug NDC blobs."""
    q = f"{base_no_date_q}+AND+receivedate:[{w0}+TO+{w1}]"
    total = _count_openfda_total(q)
    if total == 0:
        return set()
    if total < 450:
        enc = urllib.parse.quote(q, safe=':+[]()"')
        payload = fetch_json(
            f"https://api.fda.gov/drug/event.json?search={enc}&count=safetyreportid.exact&limit=500",
            cache_dir=CACHE_DIR,
            require_meta_results=False,
            min_sleep_s=0.15,
        )
        sids = {str(r["term"]).strip() for r in payload.get("results", []) if r.get("term")}
        if len(sids) != total:
            # Fallback to full record fetch if count bucket ever differs from total (e.g. multi-version)
            recs = fetch_all_records(
                f"https://api.fda.gov/drug/event.json?search={enc}",
                page_size=100,
                max_records=5000,
                retries=5,
                timeout=60,
                min_sleep_s=0.15,
                record_projector=lambda r: {"safetyreportid": str(r.get("safetyreportid", "")).strip()},
            )
            return {r["safetyreportid"] for r in recs}
        return sids
    d0 = dt.date(int(w0[:4]), int(w0[4:6]), int(w0[6:8]))
    d1 = dt.date(int(w1[:4]), int(w1[4:6]), int(w1[6:8]))
    if d0 >= d1:
        enc = urllib.parse.quote(q, safe=':+[]()"')
        recs = fetch_all_records(
            f"https://api.fda.gov/drug/event.json?search={enc}",
            page_size=100,
            max_records=5000,
            retries=5,
            timeout=60,
            min_sleep_s=0.15,
            record_projector=lambda r: {"safetyreportid": str(r.get("safetyreportid", "")).strip()},
        )
        return {r["safetyreportid"] for r in recs}
    mid = d0 + dt.timedelta(days=(d1 - d0).days // 2)
    mid_next = mid + dt.timedelta(days=1)
    left = _fetch_exact_sids_via_count(base_no_date_q, w0, mid.strftime("%Y%m%d"))
    right = _fetch_exact_sids_via_count(base_no_date_q, mid_next.strftime("%Y%m%d"), w1)
    return left | right


def _fetch_stratum_cohort(stratum: str, generic: str) -> tuple[list[dict[str, Any]], int]:
    w0, w1 = STRATUM_WINDOWS[stratum]
    ind_clause = "+OR+".join(f'"{t}"' for t in sorted(INDICATION_SETS[stratum]))
    base_no_date = (
        f'patient.drug.openfda.generic_name:"{generic}"'
        f'+AND+patient.drug.drugindication:({ind_clause})'
    )
    q = f"{base_no_date}+AND+receivedate:[{w0}+TO+{w1}]"
    encoded_q = urllib.parse.quote(q, safe=':+[]()"')
    url = f"https://api.fda.gov/drug/event.json?search={encoded_q}"
    cfile = CACHE_DIR / f"cohort_v2_{stratum}_{generic}_{w0}_{w1}.json"
    # Reuse full or lean v1 cache cleanly by enriching exact seriousnessdeath / serious-infection safetyreportids live
    v1_file = CACHE_DIR / f"cohort_{stratum}_{generic}_{w0}_{w1}.json"
    if not cfile.exists() and v1_file.exists():
        v1_data = json.loads(v1_file.read_text(encoding="utf-8"))
        v1_recs = v1_data.get("records") or []
        if v1_recs and "serious" in v1_recs[0]:
            projected = [_project_lean_faers_record(r) for r in v1_recs]
            cfile.write_text(json.dumps({"expected_total": len(projected), "records": projected}), encoding="utf-8")
        elif v1_recs:
            print(f"    Enriching v1 cache for {stratum} {generic} via exact bisected OpenFDA ID queries...", flush=True)
            death_sids = _fetch_exact_sids_via_count(f"{base_no_date}+AND+seriousnessdeath:1", w0, w1)
            inf_pts = "+OR+".join(f'"{p}"' for p in sorted(COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"]))
            ser_inf_sids = _fetch_exact_sids_via_count(
                f"{base_no_date}+AND+serious:1+AND+patient.reaction.reactionmeddrapt.exact:({inf_pts})", w0, w1
            )
            ca_sids: set[str] = set()
            if stratum == "PsO_PsA" and generic == "TOFACITINIB":
                ca_sids = _fetch_exact_sids_via_count(
                    f'{base_no_date}+AND+(occurcountry:"CA"+OR+primarysourcecountry:"CA")', w0, w1
                )

            enriched = []
            for r in v1_recs:
                sid = str(r.get("safetyreportid", "")).strip()
                r2 = _project_lean_faers_record(r)
                r2["seriousnessdeath"] = "1" if sid in death_sids else ""
                r2["serious"] = "1" if (sid in ser_inf_sids or sid in death_sids) else ""
                if sid in ca_sids:
                    r2["occurcountry"] = "CA"
                enriched.append(r2)
            cfile.write_text(json.dumps({"expected_total": len(enriched), "records": enriched}), encoding="utf-8")

    print(f"    Fetching/loading {stratum} {generic} ({w0}-{w1})...", flush=True)
    raw = fetch_all_records(
        url,
        cache_file=cfile,
        page_size=100,
        max_records=25000,
        retries=5,
        timeout=60,
        min_sleep_s=0.15,
        record_projector=_project_lean_faers_record,
    )
    dedup = _dedup_faers_records(raw)
    flagged = [_record_flags(r, generic, INDICATION_SETS[stratum]) for r in dedup]
    # Harmonize query & audit definitions: strictly enforce exact indication set match (excludes tokenized phrase mismatches)
    exact_matched = [r for r in flagged if r["report_ind_hit"]]
    n_stray = len(flagged) - len(exact_matched)
    print(f"      -> {len(raw)} raw -> {len(dedup)} dedup -> {len(exact_matched)} exact-indication ({n_stray} stray phrase matches excluded)", flush=True)
    return exact_matched, n_stray


def _count_openfda_total(search_expr: str) -> int:
    encoded = urllib.parse.quote(search_expr, safe=':+[]()"')
    url = f"https://api.fda.gov/drug/event.json?search={encoded}&limit=1"
    payload = fetch_json(url, cache_dir=CACHE_DIR, require_meta_results=True)
    return int(payload["meta"]["results"]["total"])


def _fetch_openfda_meta_last_updated() -> str:
    payload = fetch_json(
        "https://api.fda.gov/drug/event.json?limit=1",
        cache_dir=CACHE_DIR,
        require_meta_results=True,
    )
    return str(payload.get("meta", {}).get("last_updated", ""))


def run_faers_head_to_head() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    # Download full individual FAERS records for all 7 dermatology cohorts
    cohort_keys = [
        ("PsO_PsA", "DEUCRAVACITINIB"),
        ("PsO_PsA", "UPADACITINIB"),
        ("PsO_PsA", "TOFACITINIB"),
        ("AD", "ABROCITINIB"),
        ("AD", "UPADACITINIB"),
        ("AA", "RITLECITINIB"),
        ("AA", "BARICITINIB"),
    ]
    cohorts: dict[tuple[str, str], list[dict[str, Any]]] = {}
    stray_excluded: dict[tuple[str, str], int] = {}
    for st, gen in cohort_keys:
        recs, n_stray = _fetch_stratum_cohort(st, gen)
        cohorts[(st, gen)] = recs
        stray_excluded[(st, gen)] = n_stray

    max_obs_recv = max(
        (r["receivedate"] for recs in cohorts.values() for r in recs if r["receivedate"]),
        default="",
    )

    # Exact post-launch contemporaneous windows for each dermatology head-to-head
    comparisons = [
        {
            "comparison_id": "PsO_PsA__DEUCRA_vs_UPA",
            "stratum": "PsO_PsA",
            "stratum_label": "Psoriasis / PsA",
            "drug_a": "DEUCRAVACITINIB",
            "drug_b": "UPADACITINIB",
            "window_start": "20220909",
            "window_end": "20261231",
            "endpoints": [
                ("VTE cluster", "composite_cluster"),
                ("Pulmonary embolism (PT)", "pure_pt"),
                ("Deep vein thrombosis (PT)", "pure_pt"),
                ("MACE cluster", "composite_cluster"),
                ("Malignancy cluster", "composite_cluster"),
                ("All-cause fatal outcome (Mortality)", "outcome_death"),
                ("Serious/opportunistic infection cluster", "composite_cluster"),
                ("Serious infection (serious=1 + cluster)", "serious_composite"),
                ("Herpes zoster (PT)", "pure_pt"),
                ("Pneumonia (PT)", "pure_pt"),
                ("Cytopenia cluster", "composite_cluster"),
                ("Acneiform/follicular cluster", "composite_cluster"),
                ("Acne (PT)", "pure_pt"),
                ("Folliculitis (PT)", "pure_pt"),
                ("Oral ulcer/stomatitis cluster", "composite_cluster"),
                ("Aphthous ulcer (PT)", "pure_pt"),
                ("Blood CPK increased (PT)", "pure_pt"),
            ],
        },
        {
            "comparison_id": "PsO_PsA__DEUCRA_vs_TOFA",
            "stratum": "PsO_PsA",
            "stratum_label": "Psoriasis / PsA",
            "drug_a": "DEUCRAVACITINIB",
            "drug_b": "TOFACITINIB",
            "window_start": "20220909",
            "window_end": "20261231",
            "endpoints": [
                ("VTE cluster", "composite_cluster"),
                ("Pulmonary embolism (PT)", "pure_pt"),
                ("MACE cluster", "composite_cluster"),
                ("Malignancy cluster", "composite_cluster"),
                ("All-cause fatal outcome (Mortality)", "outcome_death"),
                ("Serious/opportunistic infection cluster", "composite_cluster"),
                ("Serious infection (serious=1 + cluster)", "serious_composite"),
                ("Herpes zoster (PT)", "pure_pt"),
                ("Pneumonia (PT)", "pure_pt"),
                ("Cytopenia cluster", "composite_cluster"),
                ("Acneiform/follicular cluster", "composite_cluster"),
                ("Acne (PT)", "pure_pt"),
                ("Folliculitis (PT)", "pure_pt"),
                ("Oral ulcer/stomatitis cluster", "composite_cluster"),
                ("Blood CPK increased (PT)", "pure_pt"),
            ],
        },
        {
            "comparison_id": "AD__ABRO_vs_UPA",
            "stratum": "AD",
            "stratum_label": "Atopic Dermatitis",
            "drug_a": "ABROCITINIB",
            "drug_b": "UPADACITINIB",
            "window_start": "20220114",
            "window_end": "20261231",
            "endpoints": [
                ("Nausea (PT)", "pure_pt"),
                ("Acne (PT)", "pure_pt"),
                ("Herpes zoster (PT)", "pure_pt"),
                ("Serious/opportunistic infection cluster", "composite_cluster"),
                ("Serious infection (serious=1 + cluster)", "serious_composite"),
                ("All-cause fatal outcome (Mortality)", "outcome_death"),
                ("Blood CPK increased (PT)", "pure_pt"),
                ("VTE cluster", "composite_cluster"),
                ("MACE cluster", "composite_cluster"),
                ("Malignancy cluster", "composite_cluster"),
                ("Cytopenia cluster", "composite_cluster"),
                ("Conjunctivitis (PT)", "pure_pt"),
            ],
        },
        {
            "comparison_id": "AA__RITLE_vs_BARI",
            "stratum": "AA",
            "stratum_label": "Alopecia Areata",
            "drug_a": "RITLECITINIB",
            "drug_b": "BARICITINIB",
            "window_start": "20230623",
            "window_end": "20261231",
            "endpoints": [
                ("Herpes zoster (PT)", "pure_pt"),
                ("Serious/opportunistic infection cluster", "composite_cluster"),
                ("Serious infection (serious=1 + cluster)", "serious_composite"),
                ("All-cause fatal outcome (Mortality)", "outcome_death"),
                ("Acne (PT)", "pure_pt"),
                ("Urticaria (PT)", "pure_pt"),
                ("VTE cluster", "composite_cluster"),
                ("MACE cluster", "composite_cluster"),
                ("Malignancy cluster", "composite_cluster"),
                ("Cytopenia cluster", "composite_cluster"),
                ("Blood CPK increased (PT)", "pure_pt"),
            ],
        },
    ]

    stratum_summary_rows: list[dict[str, Any]] = []
    endpoint_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    substrat_rows: list[dict[str, Any]] = []
    duration_rows: list[dict[str, Any]] = []

    window_for_cohort = {
        ("PsO_PsA", "DEUCRAVACITINIB"): ("20220909", "20261231"),
        ("PsO_PsA", "UPADACITINIB"): ("20220909", "20261231"),
        ("PsO_PsA", "TOFACITINIB"): ("20220909", "20261231"),
        ("AD", "ABROCITINIB"): ("20220114", "20261231"),
        ("AD", "UPADACITINIB"): ("20220114", "20261231"),
        ("AA", "RITLECITINIB"): ("20230623", "20261231"),
        ("AA", "BARICITINIB"): ("20230623", "20261231"),
    }
    for (st, gen), recs in cohorts.items():
        w0, w1 = window_for_cohort[(st, gen)]
        in_win = [r for r in recs if w0 <= r["receivedate"] <= w1]
        durs = [r["duration_days"] for r in in_win if r["duration_days"] is not None]
        duration_rows.append(
            {
                "stratum": st,
                "drug": gen,
                "window_start": w0,
                "window_end": w1,
                "n_stray_phrase_excluded": stray_excluded[(st, gen)],
                "n_dedup_reports": len(in_win),
                "n_drug_entry_indication": sum(1 for r in in_win if r["entry_ind_hit"]),
                "n_drug_entry_suspect_role1": sum(1 for r in in_win if r["entry_suspect_ind_hit"]),
                "n_with_valid_dates": len(durs),
                "date_completeness_pct": round(100.0 * len(durs) / len(in_win), 2) if in_win else 0.0,
                "median_start_to_stop_or_receipt_days": round(float(np.median(durs)), 1) if durs else float("nan"),
                "iqr_low_days": round(float(np.percentile(durs, 25)), 1) if durs else float("nan"),
                "iqr_high_days": round(float(np.percentile(durs, 75)), 1) if durs else float("nan"),
                "duration_label": (
                    f"median start-to-stop/receipt duration {np.median(durs):.1f} d "
                    f"(IQR {np.percentile(durs, 25):.1f}-{np.percentile(durs, 75):.1f} d; "
                    f"0 <= days <= 3,650; n = {len(durs)}/{len(in_win)} with dates)"
                )
                if durs
                else "no valid dates",
            }
        )

    def _pt_lookup(ep_name: str, ep_type: str) -> set[str]:
        return PURE_PTS[ep_name] if ep_type == "pure_pt" else COMPOSITE_CLUSTERS[ep_name]

    def _endpoint_hit(rec: dict[str, Any], ep_name: str, ep_type: str) -> bool:
        if ep_type == "outcome_death":
            return bool(rec["is_death"])
        if ep_type == "serious_composite":
            return bool(rec["is_serious"]) and bool(rec["pts"] & COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"])
        return bool(rec["pts"] & _pt_lookup(ep_name, ep_type))

    # Tofacitinib non-qualifying subgroup audit (exact denominator = reports without same-entry PsO/PsA indication)
    tofa_all = cohorts[("PsO_PsA", "TOFACITINIB")]
    tofa_nonqual = [r for r in tofa_all if not r["entry_ind_hit"]]
    tofa_nonqual_n = len(tofa_nonqual)
    tofa_nonqual_audit = {
        "n_tofa_total_exact_ind": len(tofa_all),
        "n_tofa_entry_ind": len(tofa_all) - tofa_nonqual_n,
        "n_tofa_nonqual_denominator": tofa_nonqual_n,
        "pct_tofa_nonqual": round(100.0 * tofa_nonqual_n / len(tofa_all), 2) if tofa_all else 0.0,
        "nonqual_folliculitis_n": sum(1 for r in tofa_nonqual if "FOLLICULITIS" in r["pts"]),
        "nonqual_folliculitis_pct": round(100.0 * sum(1 for r in tofa_nonqual if "FOLLICULITIS" in r["pts"]) / tofa_nonqual_n, 2) if tofa_nonqual_n else 0.0,
        "nonqual_stomatitis_n": sum(1 for r in tofa_nonqual if "STOMATITIS" in r["pts"]),
        "nonqual_stomatitis_pct": round(100.0 * sum(1 for r in tofa_nonqual if "STOMATITIS" in r["pts"]) / tofa_nonqual_n, 2) if tofa_nonqual_n else 0.0,
        "nonqual_pneumonia_n": sum(1 for r in tofa_nonqual if "PNEUMONIA" in r["pts"]),
        "nonqual_pneumonia_pct": round(100.0 * sum(1 for r in tofa_nonqual if "PNEUMONIA" in r["pts"]) / tofa_nonqual_n, 2) if tofa_nonqual_n else 0.0,
        "nonqual_canada_n": sum(1 for r in tofa_nonqual if r["country"] == "CA"),
        "nonqual_canada_pct": round(100.0 * sum(1 for r in tofa_nonqual if r["country"] == "CA") / tofa_nonqual_n, 2) if tofa_nonqual_n else 0.0,
    }

    for comp in comparisons:
        st = comp["stratum"]
        da, db = comp["drug_a"], comp["drug_b"]
        w0, w1 = comp["window_start"], comp["window_end"]
        recs_a_all = [r for r in cohorts[(st, da)] if w0 <= r["receivedate"] <= w1]
        recs_b_all = [r for r in cohorts[(st, db)] if w0 <= r["receivedate"] <= w1]

        sids_a = {r["sid"] for r in recs_a_all}
        sids_b = {r["sid"] for r in recs_b_all}
        shared_sids = sids_a & sids_b

        # Strictly disjoint cohorts: 0 shared safetyreportids
        recs_a = [r for r in recs_a_all if r["sid"] not in shared_sids]
        recs_b = [r for r in recs_b_all if r["sid"] not in shared_sids]
        assert len({r["sid"] for r in recs_a} & {r["sid"] for r in recs_b}) == 0

        stratum_summary_rows.append(
            {
                "comparison_id": comp["comparison_id"],
                "stratum": comp["stratum_label"],
                "window_start": w0,
                "window_end": w1,
                "drug_a": da,
                "drug_b": db,
                "n_a_before_disjoint": len(recs_a_all),
                "n_b_before_disjoint": len(recs_b_all),
                "n_shared_excluded": len(shared_sids),
                "n_a_disjoint": len(recs_a),
                "n_b_disjoint": len(recs_b),
                "n_a_entry_ind": sum(1 for r in recs_a if r["entry_ind_hit"]),
                "n_b_entry_ind": sum(1 for r in recs_b if r["entry_ind_hit"]),
                "n_a_entry_suspect": sum(1 for r in recs_a if r["entry_suspect_ind_hit"]),
                "n_b_entry_suspect": sum(1 for r in recs_b if r["entry_suspect_ind_hit"]),
                "comparator_b_tier_note": "Individual-record full audit",
            }
        )

        for ep_name, ep_type in comp["endpoints"]:
            for tier_name, filt_fn in [
                ("primary_report_indication", lambda r: True),
                ("sensitivity_drug_entry_indication", lambda r: r["entry_ind_hit"]),
                ("sensitivity_drug_entry_suspect_role1", lambda r: r["entry_suspect_ind_hit"]),
            ]:
                sub_a = [r for r in recs_a if filt_fn(r)]
                sub_b = [r for r in recs_b if filt_fn(r)]
                a_cnt = sum(1 for r in sub_a if _endpoint_hit(r, ep_name, ep_type))
                b_cnt = len(sub_a) - a_cnt
                c_cnt = sum(1 for r in sub_b if _endpoint_hit(r, ep_name, ep_type))
                d_cnt = len(sub_b) - c_cnt
                res = safe_fisher_2x2(a_cnt, b_cnt, c_cnt, d_cnt)
                row = {
                    "comparison_id": comp["comparison_id"],
                    "stratum": comp["stratum_label"],
                    "window": f"{w0}-{w1}",
                    "drug_a": da,
                    "drug_b": db,
                    "endpoint": ep_name,
                    "endpoint_type": ep_type,
                    "attribution_tier": tier_name,
                    "n_a_events": a_cnt,
                    "n_a_total": len(sub_a),
                    "pct_a": round(100.0 * res["p1"], 3) if not math.isnan(res["p1"]) else float("nan"),
                    "n_b_events": c_cnt,
                    "n_b_total": len(sub_b),
                    "pct_b": round(100.0 * res["p2"], 3) if not math.isnan(res["p2"]) else float("nan"),
                    "proportion_ratio": round(res["proportion_ratio"], 4) if math.isfinite(res["proportion_ratio"]) else res["proportion_ratio"],
                    "or_raw": round(res["or_raw"], 4) if math.isfinite(res["or_raw"]) else res["or_raw"],
                    "or_reported": round(res["or_reported"], 4) if math.isfinite(res["or_reported"]) else res["or_reported"],
                    "ci95_low": round(res["ci95_low"], 4) if math.isfinite(res["ci95_low"]) else res["ci95_low"],
                    "ci95_high": round(res["ci95_high"], 4) if math.isfinite(res["ci95_high"]) else res["ci95_high"],
                    "or_method": res["or_method"],
                    "fisher_p": res["fisher_p"],
                }
                if tier_name == "primary_report_indication":
                    endpoint_rows.append(row)
                else:
                    sensitivity_rows.append(row)

        # Pure PSORIASIS-only vs. Pure PSORIATIC ARTHROPATHY-only sub-stratification (Simpson's paradox check!)
        if st == "PsO_PsA":
            sub_eps = [
                ("VTE cluster", "composite_cluster"),
                ("MACE cluster", "composite_cluster"),
                ("Malignancy cluster", "composite_cluster"),
                ("All-cause fatal outcome (Mortality)", "outcome_death"),
                ("Serious/opportunistic infection cluster", "composite_cluster"),
                ("Serious infection (serious=1 + cluster)", "serious_composite"),
                ("Cytopenia cluster", "composite_cluster"),
                ("Acne (PT)", "pure_pt"),
                ("Folliculitis (PT)", "pure_pt"),
                ("Oral ulcer/stomatitis cluster", "composite_cluster"),
                ("Aphthous ulcer (PT)", "pure_pt"),
            ]
            for sub_label, tier_name, fn_filt in [
                ("Pure_PSORIASIS_only", "report_level", lambda r: r["report_ind_set"] == {"PSORIASIS"}),
                ("Pure_PSORIASIS_only", "drug_entry_suspect_role1", lambda r: r["entry_suspect_ind_set"] == {"PSORIASIS"}),
                ("Pure_PSORIATIC_ARTHROPATHY_only", "report_level", lambda r: r["report_ind_set"] == {"PSORIATIC ARTHROPATHY"}),
                ("Pure_PSORIATIC_ARTHROPATHY_only", "drug_entry_suspect_role1", lambda r: r["entry_suspect_ind_set"] == {"PSORIATIC ARTHROPATHY"}),
            ]:
                sa = [r for r in recs_a if fn_filt(r)]
                sb = [r for r in recs_b if fn_filt(r)]
                for ep_name, ep_type in sub_eps:
                    a_cnt = sum(1 for r in sa if _endpoint_hit(r, ep_name, ep_type))
                    b_cnt = len(sa) - a_cnt
                    c_cnt = sum(1 for r in sb if _endpoint_hit(r, ep_name, ep_type))
                    d_cnt = len(sb) - c_cnt
                    res = safe_fisher_2x2(a_cnt, b_cnt, c_cnt, d_cnt)
                    substrat_rows.append(
                        {
                            "comparison_id": comp["comparison_id"],
                            "sub_stratum": sub_label,
                            "attribution_tier": tier_name,
                            "drug_a": da,
                            "drug_b": db,
                            "endpoint": ep_name,
                            "endpoint_type": ep_type,
                            "n_a_events": a_cnt,
                            "n_a_total": len(sa),
                            "pct_a": round(100.0 * res["p1"], 3) if not math.isnan(res["p1"]) else float("nan"),
                            "n_b_events": c_cnt,
                            "n_b_total": len(sb),
                            "pct_b": round(100.0 * res["p2"], 3) if not math.isnan(res["p2"]) else float("nan"),
                            "or_raw": round(res["or_raw"], 4) if math.isfinite(res["or_raw"]) else res["or_raw"],
                            "or_reported": round(res["or_reported"], 4) if math.isfinite(res["or_reported"]) else res["or_reported"],
                            "ci95_low": round(res["ci95_low"], 4) if math.isfinite(res["ci95_low"]) else res["ci95_low"],
                            "ci95_high": round(res["ci95_high"], 4) if math.isfinite(res["ci95_high"]) else res["ci95_high"],
                            "or_method": res["or_method"],
                            "fisher_p": res["fisher_p"],
                        }
                    )

    # Non-JAK biologic negative control calibration in AD (2022-01-14 to 2026-12-31):
    # ABROCITINIB vs DUPILUMAB and UPADACITINIB vs DUPILUMAB (strictly disjoint via OpenFDA NOT clause)
    dupi_base = (
        'patient.drug.openfda.generic_name:"DUPILUMAB"'
        '+AND+patient.drug.drugindication.exact:("Dermatitis+atopic"+OR+"Eczema")'
        '+AND+receivedate:[20220114+TO+20261231]'
        '+AND+NOT+patient.drug.openfda.generic_name:("ABROCITINIB"+OR+"UPADACITINIB")'
    )
    n_dupi_ad = _count_openfda_total(dupi_base)
    ad_cal_eps = [
        ("Acne (PT)", "pure_pt"),
        ("Nausea (PT)", "pure_pt"),
        ("Herpes zoster (PT)", "pure_pt"),
        ("Blood CPK increased (PT)", "pure_pt"),
        ("VTE cluster", "composite_cluster"),
        ("MACE cluster", "composite_cluster"),
        ("Conjunctivitis (PT)", "pure_pt"),
    ]
    dupi_counts: dict[str, int] = {}
    for ep_name, ep_type in ad_cal_eps:
        pts = _pt_lookup(ep_name, ep_type)
        pt_clause = "+OR+".join(f'"{p}"' for p in sorted(pts))
        dupi_counts[ep_name] = _count_openfda_total(f"{dupi_base}+AND+patient.reaction.reactionmeddrapt.exact:({pt_clause})")

    for jak_drug in ("ABROCITINIB", "UPADACITINIB"):
        recs_j = [
            r
            for r in cohorts[("AD", jak_drug)]
            if "20220114" <= r["receivedate"] <= "20261231" and "DUPILUMAB" not in r["all_generics"]
        ]
        n_j_excluded_dupi = sum(
            1
            for r in cohorts[("AD", jak_drug)]
            if "20220114" <= r["receivedate"] <= "20261231" and "DUPILUMAB" in r["all_generics"]
        )
        stratum_summary_rows.append(
            {
                "comparison_id": f"AD__{jak_drug[:4]}_vs_DUPI_negctrl",
                "stratum": "Atopic Dermatitis (Biologic Negative Control)",
                "window_start": "20220114",
                "window_end": "20261231",
                "drug_a": jak_drug,
                "drug_b": "DUPILUMAB",
                "n_a_before_disjoint": len(recs_j) + n_j_excluded_dupi,
                "n_b_before_disjoint": n_dupi_ad,
                "n_shared_excluded": n_j_excluded_dupi,
                "n_a_disjoint": len(recs_j),
                "n_b_disjoint": n_dupi_ad,
                "n_a_entry_ind": sum(1 for r in recs_j if r["entry_ind_hit"]),
                "n_b_entry_ind": np.nan,
                "n_a_entry_suspect": sum(1 for r in recs_j if r["entry_suspect_ind_hit"]),
                "n_b_entry_suspect": np.nan,
                "comparator_b_tier_note": "Aggregate OpenFDA report-level counts (n > max_records)",
            }
        )
        for ep_name, ep_type in ad_cal_eps:
            pt_set = _pt_lookup(ep_name, ep_type)
            a_cnt = sum(1 for r in recs_j if r["pts"] & pt_set)
            b_cnt = len(recs_j) - a_cnt
            c_cnt = dupi_counts[ep_name]
            d_cnt = n_dupi_ad - c_cnt
            res = safe_fisher_2x2(a_cnt, b_cnt, c_cnt, d_cnt)
            endpoint_rows.append(
                {
                    "comparison_id": f"AD__{jak_drug[:4]}_vs_DUPI_negctrl",
                    "stratum": "Atopic Dermatitis (Biologic Negative Control)",
                    "window": "20220114-20261231",
                    "drug_a": jak_drug,
                    "drug_b": "DUPILUMAB",
                    "endpoint": ep_name,
                    "endpoint_type": ep_type,
                    "attribution_tier": "primary_report_indication",
                    "n_a_events": a_cnt,
                    "n_a_total": len(recs_j),
                    "pct_a": round(100.0 * res["p1"], 3),
                    "n_b_events": c_cnt,
                    "n_b_total": n_dupi_ad,
                    "pct_b": round(100.0 * res["p2"], 3),
                    "proportion_ratio": round(res["proportion_ratio"], 4) if math.isfinite(res["proportion_ratio"]) else res["proportion_ratio"],
                    "or_raw": round(res["or_raw"], 4) if math.isfinite(res["or_raw"]) else res["or_raw"],
                    "or_reported": round(res["or_reported"], 4) if math.isfinite(res["or_reported"]) else res["or_reported"],
                    "ci95_low": round(res["ci95_low"], 4) if math.isfinite(res["ci95_low"]) else res["ci95_low"],
                    "ci95_high": round(res["ci95_high"], 4) if math.isfinite(res["ci95_high"]) else res["ci95_high"],
                    "or_method": res["or_method"],
                    "fisher_p": res["fisher_p"],
                }
            )

    df_stratum = pd.DataFrame(stratum_summary_rows)
    df_ep = pd.DataFrame(endpoint_rows)
    df_sens = pd.DataFrame(sensitivity_rows)
    df_sub = pd.DataFrame(substrat_rows)
    df_dur = pd.DataFrame(duration_rows)

    # Apply BH FDR within each comparison_id and globally across primary endpoints
    df_ep["q_bh_within"] = np.nan
    for cid, grp in df_ep.groupby("comparison_id"):
        valid = grp["fisher_p"].notna()
        if valid.any():
            _, qv, _, _ = multipletests(grp.loc[valid, "fisher_p"].values, method="fdr_bh")
            df_ep.loc[grp.index[valid], "q_bh_within"] = qv
    valid_all = df_ep["fisher_p"].notna()
    df_ep["q_bh_global"] = np.nan
    _, q_glob, _, _ = multipletests(df_ep.loc[valid_all, "fisher_p"].values, method="fdr_bh")
    df_ep.loc[valid_all, "q_bh_global"] = q_glob

    df_sens["q_bh_within"] = np.nan
    for (cid, tier), grp in df_sens.groupby(["comparison_id", "attribution_tier"]):
        valid = grp["fisher_p"].notna()
        if valid.any():
            _, qv, _, _ = multipletests(grp.loc[valid, "fisher_p"].values, method="fdr_bh")
            df_sens.loc[grp.index[valid], "q_bh_within"] = qv

    df_sub["q_bh_within"] = np.nan
    for (cid, slbl, tier), grp in df_sub.groupby(["comparison_id", "sub_stratum", "attribution_tier"]):
        valid = grp["fisher_p"].notna()
        if valid.any():
            _, qv, _, _ = multipletests(grp.loc[valid, "fisher_p"].values, method="fdr_bh")
            df_sub.loc[grp.index[valid], "q_bh_within"] = qv

    df_stratum.to_csv(RESULTS_DIR / "faers_stratum_summary.csv", index=False)
    df_ep.to_csv(RESULTS_DIR / "faers_head_to_head_endpoints.csv", index=False)
    df_sens.to_csv(RESULTS_DIR / "faers_sensitivity_audit.csv", index=False)
    df_sub.to_csv(RESULTS_DIR / "faers_pso_vs_psa_substratification.csv", index=False)
    df_dur.to_csv(RESULTS_DIR / "faers_duration_summary.csv", index=False)

    meta_extra = {
        "openfda_last_updated": _fetch_openfda_meta_last_updated(),
        "observed_latest_receivedate": f"{max_obs_recv[:4]}-{max_obs_recv[4:6]}-{max_obs_recv[6:8]}" if len(max_obs_recv) == 8 else max_obs_recv,
        "total_stray_phrase_reports_excluded": int(sum(stray_excluded.values())),
        "stray_excluded_by_cohort": {f"{st}_{gen}": int(v) for (st, gen), v in stray_excluded.items()},
        "tofacitinib_nonqualifying_audit": tofa_nonqual_audit,
    }
    return df_stratum, df_ep, df_sens, df_sub, df_dur, meta_extra


# =============================================================================
# Part 3: Label-Anchored Exact Two-Sided Fisher DDI Co-Reporting Forensics
#         (with Systemic Ketoconazole Filter & Patient-Cluster Deduplication)
# =============================================================================

DDI_SCENARIOS = [
    {
        "ddi_id": "ABRO_antiplatelet_bleeding",
        "index_drug": "ABROCITINIB",
        "brand": "CIBINQO",
        "codrug_label": "Antiplatelets (Aspirin / Clopidogrel)",
        "codrug_generics": ["ASPIRIN", "CLOPIDOGREL"],
        "event_label": "Bleeding / Haemorrhage cluster",
        "event_pts": [
            "HAEMORRHAGE",
            "GASTROINTESTINAL HAEMORRHAGE",
            "EPISTAXIS",
            "CONTUSION",
            "RECTAL HAEMORRHAGE",
            "HAEMATOMA",
            "ECCHYMOSIS",
            "UPPER GASTROINTESTINAL HAEMORRHAGE",
            "HAEMATURIA",
            "THROMBOCYTOPENIA",
        ],
        "window_start": "20220114",
        "protopathic_bias_flag": False,
        "label_anchor": "CIBINQO Sec 4 (Contraindications), Sec 5.5 (Thrombosis), Sec 5.7 & Sec 7.2 (Table 5): antiplatelet therapy contraindicated during first 3 mo except <=81 mg/d aspirin",
    },
    {
        "ddi_id": "ABRO_cyp2c19_2c9_inh_nausea_cytopenia",
        "index_drug": "ABROCITINIB",
        "brand": "CIBINQO",
        "codrug_label": "CYP2C19/2C9 inhibitors (Fluconazole/Fluvoxamine/Omeprazole)",
        "codrug_generics": ["FLUCONAZOLE", "FLUVOXAMINE", "OMEPRAZOLE"],
        "event_label": "Nausea / Cytopenia / Herpes zoster cluster",
        "event_pts": ["NAUSEA", "THROMBOCYTOPENIA", "LYMPHOPENIA", "ANAEMIA", "HERPES ZOSTER"],
        "window_start": "20220114",
        "protopathic_bias_flag": True,
        "label_anchor": "CIBINQO Sec 7.1: reduce dose to 50 mg with strong CYP2C19 inhibitors; avoid dual strong CYP2C19/2C9 inhibitors",
    },
    {
        "ddi_id": "UPA_strong_cyp3a4_inh_infection",
        "index_drug": "UPADACITINIB",
        "brand": "RINVOQ",
        "codrug_label": "Systemic strong CYP3A4 inhibitors (Clarithromycin/Oral Azoles/Ritonavir/Nirmatrelvir)",
        "codrug_generics": ["CLARITHROMYCIN", "KETOCONAZOLE", "ITRACONAZOLE", "VORICONAZOLE", "RITONAVIR", "NIRMATRELVIR"],
        "event_label": "Serious/opportunistic infection cluster",
        "event_pts": sorted(COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"]),
        "window_start": "20220101",
        "protopathic_bias_flag": True,
        "label_anchor": "RINVOQ Sec 7.1: dosage modification/caution with strong CYP3A4 inhibitors (30 mg->15 mg AD; UC/CD adjustments); protopathic antimicrobial-infection bias caveat",
    },
    {
        "ddi_id": "UPA_strong_cyp3a4_inh_cytopenia",
        "index_drug": "UPADACITINIB",
        "brand": "RINVOQ",
        "codrug_label": "Systemic strong CYP3A4 inhibitors (Clarithromycin/Oral Azoles/Ritonavir/Nirmatrelvir)",
        "codrug_generics": ["CLARITHROMYCIN", "KETOCONAZOLE", "ITRACONAZOLE", "VORICONAZOLE", "RITONAVIR", "NIRMATRELVIR"],
        "event_label": "Cytopenia cluster",
        "event_pts": sorted(COMPOSITE_CLUSTERS["Cytopenia cluster"]),
        "window_start": "20220101",
        "protopathic_bias_flag": False,
        "label_anchor": "RINVOQ Sec 5.9 (Laboratory Abnormalities) & Sec 7.1: elevated upadacitinib exposure with strong CYP3A4 inhibitors",
    },
    {
        "ddi_id": "UPA_strong_cyp3a4_ind_ineffective",
        "index_drug": "UPADACITINIB",
        "brand": "RINVOQ",
        "codrug_label": "Strong CYP3A4 inducers (Rifampin/Carbamazepine/Phenytoin)",
        "codrug_generics": ["RIFAMPIN", "CARBAMAZEPINE", "PHENYTOIN"],
        "event_label": "Drug ineffective (PT)",
        "event_pts": ["DRUG INEFFECTIVE"],
        "window_start": "20220101",
        "protopathic_bias_flag": False,
        "label_anchor": "RINVOQ Sec 7.2: coadministration with strong CYP3A4 inducers not recommended (reduced exposure/efficacy)",
    },
    {
        "ddi_id": "TOFA_cyp3a4_2c19_inh_infection",
        "index_drug": "TOFACITINIB",
        "brand": "XELJANZ",
        "codrug_label": "Systemic strong CYP3A4 / mod+2C19 inhibitors (Fluconazole/Clarithromycin/Oral Azoles/Ritonavir)",
        "codrug_generics": ["FLUCONAZOLE", "CLARITHROMYCIN", "KETOCONAZOLE", "ITRACONAZOLE", "VORICONAZOLE", "RITONAVIR"],
        "event_label": "Serious/opportunistic infection cluster",
        "event_pts": sorted(COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"]),
        "window_start": "20220101",
        "protopathic_bias_flag": True,
        "label_anchor": "XELJANZ Sec 7.1: dosage reduction required with strong CYP3A4 inhibitors or fluconazole; protopathic antimicrobial-infection bias caveat",
    },
    {
        "ddi_id": "TOFA_cyp3a4_2c19_inh_cytopenia",
        "index_drug": "TOFACITINIB",
        "brand": "XELJANZ",
        "codrug_label": "Systemic strong CYP3A4 / mod+2C19 inhibitors (Fluconazole/Clarithromycin/Oral Azoles/Ritonavir)",
        "codrug_generics": ["FLUCONAZOLE", "CLARITHROMYCIN", "KETOCONAZOLE", "ITRACONAZOLE", "VORICONAZOLE", "RITONAVIR"],
        "event_label": "Cytopenia cluster",
        "event_pts": sorted(COMPOSITE_CLUSTERS["Cytopenia cluster"]),
        "window_start": "20220101",
        "protopathic_bias_flag": False,
        "label_anchor": "XELJANZ Sec 5.9 (Laboratory Abnormalities) & Sec 7.1: exposure-driven hematologic toxicity with strong CYP3A4/2C19 inhibitors",
    },
    {
        "ddi_id": "BARI_oat3_or_immunosupp_infection",
        "index_drug": "BARICITINIB",
        "brand": "OLUMIANT",
        "codrug_label": "Immunosuppressant/Steroid co-therapy (Prednisone/Methotrexate)",
        "codrug_generics": ["PREDNISONE", "METHOTREXATE"],
        "event_label": "Serious/opportunistic infection cluster",
        "event_pts": sorted(COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"]),
        "window_start": "20220101",
        "protopathic_bias_flag": False,
        "label_anchor": "OLUMIANT Sec 5.1 & Sec 7.2: additive immunosuppression infection risk; strong OAT3 inhibitors (probenecid) require dose reduction",
    },
    {
        "ddi_id": "BARI_probenecid_oat3_audit",
        "index_drug": "BARICITINIB",
        "brand": "OLUMIANT",
        "codrug_label": "Strong OAT3 inhibitor (Probenecid)",
        "codrug_generics": ["PROBENECID"],
        "event_label": "Serious/opportunistic infection or Cytopenia",
        "event_pts": sorted(
            COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"] | COMPOSITE_CLUSTERS["Cytopenia cluster"]
        ),
        "window_start": "20220101",
        "protopathic_bias_flag": False,
        "label_anchor": "OLUMIANT Sec 7.1: reduce baricitinib dose with strong OAT3 inhibitors such as probenecid (0 co-reports; non-estimable)",
    },
    {
        "ddi_id": "RITLE_cyp3a4_1a2_sub_ae",
        "index_drug": "RITLECITINIB",
        "brand": "LITFULO",
        "codrug_label": "CYP3A/CYP1A2 substrates or inducers (Tizanidine/Theophylline/Rifampin/Carbamazepine/Midazolam)",
        "codrug_generics": ["TIZANIDINE", "THEOPHYLLINE", "RIFAMPIN", "CARBAMAZEPINE", "MIDAZOLAM"],
        "event_label": "CNS / Infection / Inefficacy cluster",
        "event_pts": ["SOMNOLENCE", "DIZZINESS", "HYPOTENSION", "DRUG INEFFECTIVE", "HERPES ZOSTER", "PNEUMONIA"],
        "window_start": "20230623",
        "protopathic_bias_flag": False,
        "label_anchor": "LITFULO Sec 7.1-7.2: inhibits CYP3A & CYP1A2 substrates (narrow TI); avoid strong CYP3A inducers",
    },
    {
        "ddi_id": "DEUCRA_statin_bcrp_oatp_cpk_negctrl",
        "index_drug": "DEUCRAVACITINIB",
        "brand": "SOTYKTU",
        "codrug_label": "BCRP/OATP substrate co-drugs (Rosuvastatin/Atorvastatin/Methotrexate)",
        "codrug_generics": ["ROSUVASTATIN", "ATORVASTATIN", "METHOTREXATE"],
        "event_label": "CPK / Rhabdomyolysis / Myalgia cluster",
        "event_pts": ["BLOOD CREATINE PHOSPHOKINASE INCREASED", "RHABDOMYOLYSIS", "MYALGIA"],
        "window_start": "20220909",
        "protopathic_bias_flag": False,
        "label_anchor": "SOTYKTU Sec 5.5 (Rhabdomyolysis/CPK) & Sec 12.3: no clinically meaningful PK DDI with rosuvastatin/methotrexate (underpowered null check)",
    },
    {
        "ddi_id": "DEUCRA_cyp1a2_ppi_infection_negctrl",
        "index_drug": "DEUCRAVACITINIB",
        "brand": "SOTYKTU",
        "codrug_label": "PPI / OCT1 co-drugs (Omeprazole/Metformin)",
        "codrug_generics": ["OMEPRAZOLE", "METFORMIN"],
        "event_label": "Serious/opportunistic infection cluster",
        "event_pts": sorted(COMPOSITE_CLUSTERS["Serious/opportunistic infection cluster"]),
        "window_start": "20220909",
        "protopathic_bias_flag": False,
        "label_anchor": "SOTYKTU Sec 12.3: no clinically meaningful PK DDI with gastric pH-modifying agents or OCT1 substrates (underpowered null check)",
    },
]

TOPICAL_KEYWORDS = ("FOAM", "CREAM", "SHAMPOO", "GEL", "OINTMENT", "LOTION", "TOPICAL", "CUTANEOUS", "SPRAY", "WASH")
ORAL_KEYWORDS = ("TABLET", "CAPSULE", "ORAL", "PILL")


def _record_has_systemic_codrug(rec: dict[str, Any], codrug_generics: list[str]) -> tuple[bool, bool]:
    """Return (has_valid_systemic_codrug, excluded_for_topical_ketoconazole_only).

    For KETOCONAZOLE, strictly exclude explicitly topical formulations (cream/shampoo/foam/gel/ointment/topical/
    route 061) as well as unspecified-route ketoconazole (including unspecified-route Nizoral, which is
    overwhelmingly topical dermatology use post-2013 FDA oral ketoconazole restriction), retaining KETOCONAZOLE
    (including oral Nizoral tablets) only when oral/systemic route or tablet/capsule dosage form is explicitly
    specified without topical keywords. All other listed systemic drugs pass directly.
    """
    drugs = (rec.get("patient") or {}).get("drug") or []
    has_systemic = False
    saw_keto_non_oral = False
    target_set = [g.upper() for g in codrug_generics]
    for d in drugs:
        glist = [str(g).upper() for g in ((d.get("openfda") or {}).get("generic_name") or [])]
        mp = str(d.get("medicinalproduct", "")).upper()
        form = str(d.get("drugdosageform", "")).upper()
        route = str(d.get("drugadministrationroute", "")).strip()
        for tg in target_set:
            matched = any(tg in g for g in glist) or (tg in mp) or (tg == "KETOCONAZOLE" and "NIZORAL" in mp)
            if not matched:
                continue
            if tg == "KETOCONAZOLE":
                is_topical = (
                    any(k in form for k in TOPICAL_KEYWORDS)
                    or any(k in mp for k in TOPICAL_KEYWORDS)
                    or route in {"061", "065"}
                )
                is_explicit_oral = (
                    any(k in form for k in ORAL_KEYWORDS)
                    or route == "048"
                )
                if is_explicit_oral and not is_topical:
                    has_systemic = True
                else:
                    saw_keto_non_oral = True
            else:
                has_systemic = True
    return has_systemic, (not has_systemic and saw_keto_non_oral)


def _deduplicate_patient_clusters(records: list[dict[str, Any]], event_pts_set: set[str]) -> dict[str, Any]:
    """Collapse multi-manufacturer near-duplicate patient clusters using demographics + MedDRA reaction overlap.

    Two reports in a co-exposed DDI cohort are linked into one patient cluster if:
      (a) Same non-empty (country, age, sex) AND (Jaccard(pts_i, pts_j) >= 0.40 OR >= 5 shared reactions), OR
      (b) Same non-empty country AND Jaccard(pts_i, pts_j) >= 0.70 with >= 3 reactions (catches duplicate
          submissions where one manufacturer omitted age/sex).
    Uses union-find connected components; a cluster counts as event-positive if ANY report in the cluster
    carries an event PT (conservative).
    """
    n = len(records)
    if n == 0:
        return {"n_clusters": 0, "a_clusters": 0, "n_collapsed": 0, "max_cluster_size": 0, "top_cluster_country": ""}

    meta: list[tuple[str, str, str, set[str], bool]] = []
    for r in records:
        pat = r.get("patient") or {}
        country = str(r.get("occurcountry") or r.get("primarysourcecountry") or "").upper().strip()
        age = str(pat.get("patientonsetage", "")).strip()
        sex = str(pat.get("patientsex", "")).strip()
        pts = {
            str(rx.get("reactionmeddrapt", "")).upper().strip()
            for rx in (pat.get("reaction") or [])
            if rx.get("reactionmeddrapt")
        }
        ev = bool(pts & event_pts_set)
        meta.append((country, age, sex, pts, ev))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    # Group by country first for O(k^2) speed within each country
    by_country: dict[str, list[int]] = {}
    for i, (c, _, _, _, _) in enumerate(meta):
        if c:
            by_country.setdefault(c, []).append(i)

    for c, idxs in by_country.items():
        m = len(idxs)
        for ii in range(m):
            i = idxs[ii]
            _, age_i, sex_i, pts_i, _ = meta[i]
            if not pts_i:
                continue
            for jj in range(ii + 1, m):
                j = idxs[jj]
                _, age_j, sex_j, pts_j, _ = meta[j]
                if not pts_j:
                    continue
                inter = len(pts_i & pts_j)
                if inter == 0:
                    continue
                jacc = inter / len(pts_i | pts_j)
                same_demo = bool(age_i and sex_i and age_i == age_j and sex_i == sex_j)
                if (same_demo and (jacc >= 0.40 or inter >= 5)) or (jacc >= 0.70 and inter >= 3):
                    union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    a_clusters = sum(1 for members in clusters.values() if any(meta[i][4] for i in members))
    largest_members = max(clusters.values(), key=len)
    top_country = meta[largest_members[0]][0] if len(largest_members) > 1 else ""
    return {
        "n_clusters": len(clusters),
        "a_clusters": a_clusters,
        "n_collapsed": n - len(clusters),
        "max_cluster_size": len(largest_members),
        "top_cluster_country": top_country,
    }


def build_ddi_codrug_expr(codrug_generics: list[str]) -> str:
    """Build OpenFDA co-drug query expression matching the route filter (including brand-only NIZORAL for KETOCONAZOLE)."""
    codrug_clause = "+OR+".join(f'"{g}"' for g in codrug_generics)
    expr = f"patient.drug.openfda.generic_name:({codrug_clause})"
    if any(g.upper() == "KETOCONAZOLE" for g in codrug_generics):
        expr = f'({expr}+OR+patient.drug.medicinalproduct:"NIZORAL")'
    return expr


def run_ddi_forensics() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # Cache downloaded co-exposed record lists by (index_drug, tuple(codrug_generics), window_start)
    ddi_rec_cache: dict[tuple[str, tuple[str, ...], str], list[dict[str, Any]]] = {}

    for sc in DDI_SCENARIOS:
        w0 = sc["window_start"]
        idx = sc["index_drug"]
        codrug_expr = build_ddi_codrug_expr(sc["codrug_generics"])
        pt_clause = "+OR+".join(f'"{p}"' for p in sc["event_pts"])
        date_clause = f"receivedate:[{w0}+TO+20261231]"

        base_idx = f'patient.drug.openfda.generic_name:"{idx}"+AND+{date_clause}'
        with_co = f"{base_idx}+AND+{codrug_expr}"
        without_co = f"{base_idx}+AND+NOT+{codrug_expr}"

        n_with_co = _count_openfda_total(with_co)
        n_without_co = _count_openfda_total(without_co)
        a_cnt = _count_openfda_total(f"{with_co}+AND+patient.reaction.reactionmeddrapt.exact:({pt_clause})")
        c_cnt = _count_openfda_total(f"{without_co}+AND+patient.reaction.reactionmeddrapt.exact:({pt_clause})")
        b_cnt = max(0, n_with_co - a_cnt)
        d_cnt = max(0, n_without_co - c_cnt)
        res = safe_fisher_2x2(a_cnt, b_cnt, c_cnt, d_cnt)

        # Download 100% of individual co-exposed records for systemic ketoconazole filtering & duplicate-cluster forensics
        ck = (idx, tuple(sc["codrug_generics"]), w0)
        if ck not in ddi_rec_cache:
            if n_with_co == 0:
                ddi_rec_cache[ck] = []
            else:
                enc_with = urllib.parse.quote(with_co, safe=':+[]()"')
                url_with = f"https://api.fda.gov/drug/event.json?search={enc_with}"
                cfile = CACHE_DIR / f"ddi_v3_{sc['ddi_id']}.json"
                raw_ddi = fetch_all_records(
                    url_with,
                    cache_file=cfile,
                    page_size=100,
                    max_records=5000,
                    retries=5,
                    timeout=60,
                    min_sleep_s=0.15,
                    record_projector=_project_lean_faers_record,
                )
                ddi_rec_cache[ck] = _dedup_faers_records(raw_ddi)

        co_recs = ddi_rec_cache[ck]
        ev_set = set(sc["event_pts"])

        # Step 1: Exclude topical / non-oral ketoconazole-only reports
        sys_recs: list[dict[str, Any]] = []
        n_topical_keto = 0
        for r in co_recs:
            ok_sys, keto_only = _record_has_systemic_codrug(r, sc["codrug_generics"])
            if ok_sys:
                sys_recs.append(r)
            elif keto_only:
                n_topical_keto += 1

        # Step 2: Patient-cluster near-duplicate deduplication
        dedup_info = _deduplicate_patient_clusters(sys_recs, ev_set)
        a_dedup = dedup_info["a_clusters"]
        n_dedup = dedup_info["n_clusters"]
        b_dedup = max(0, n_dedup - a_dedup)
        res_dedup = safe_fisher_2x2(a_dedup, b_dedup, c_cnt, d_cnt)

        # Baseline co-drug main-effect check in general FAERS (same calendar window, excluding index drug)
        co_only_base = f'{codrug_expr}+AND+{date_clause}+AND+NOT+patient.drug.openfda.generic_name:"{idx}"'
        n_co_bg = _count_openfda_total(co_only_base)
        n_co_bg_ev = _count_openfda_total(f"{co_only_base}+AND+patient.reaction.reactionmeddrapt.exact:({pt_clause})")
        bg_pct = round(100.0 * n_co_bg_ev / n_co_bg, 3) if n_co_bg > 0 else float("nan")

        rows.append(
            {
                "ddi_id": sc["ddi_id"],
                "brand": sc["brand"],
                "index_drug": idx,
                "codrug_label": sc["codrug_label"],
                "event_label": sc["event_label"],
                "window": f"{w0}-20261231",
                "a_co_event": a_cnt,
                "n_co_total": n_with_co,
                "pct_with_codrug": round(100.0 * res["p1"], 3) if not math.isnan(res["p1"]) else float("nan"),
                "c_noco_event": c_cnt,
                "n_noco_total": n_without_co,
                "pct_without_codrug": round(100.0 * res["p2"], 3) if not math.isnan(res["p2"]) else float("nan"),
                "codrug_faers_bg_event_pct": bg_pct,
                "codrug_faers_bg_total": n_co_bg,
                "proportion_ratio": round(res["proportion_ratio"], 4) if math.isfinite(res["proportion_ratio"]) else res["proportion_ratio"],
                "or_reported": round(res["or_reported"], 4) if math.isfinite(res["or_reported"]) else res["or_reported"],
                "ci95_low": round(res["ci95_low"], 4) if math.isfinite(res["ci95_low"]) else res["ci95_low"],
                "ci95_high": round(res["ci95_high"], 4) if math.isfinite(res["ci95_high"]) else res["ci95_high"],
                "or_method": res["or_method"],
                "fisher_p": res["fisher_p"],
                "n_topical_keto_excluded": n_topical_keto,
                "n_dup_reports_collapsed": dedup_info["n_collapsed"],
                "max_dup_cluster_size": dedup_info["max_cluster_size"],
                "top_dup_cluster_country": dedup_info["top_cluster_country"],
                "a_co_event_dedup": a_dedup,
                "n_co_total_dedup": n_dedup,
                "pct_with_codrug_dedup": round(100.0 * res_dedup["p1"], 3) if not math.isnan(res_dedup["p1"]) else float("nan"),
                "or_dedup": round(res_dedup["or_reported"], 4) if math.isfinite(res_dedup["or_reported"]) else res_dedup["or_reported"],
                "ci95_low_dedup": round(res_dedup["ci95_low"], 4) if math.isfinite(res_dedup["ci95_low"]) else res_dedup["ci95_low"],
                "ci95_high_dedup": round(res_dedup["ci95_high"], 4) if math.isfinite(res_dedup["ci95_high"]) else res_dedup["ci95_high"],
                "or_method_dedup": res_dedup["or_method"],
                "fisher_p_dedup": res_dedup["fisher_p"],
                "protopathic_bias_flag": sc["protopathic_bias_flag"],
                "label_anchor": sc["label_anchor"],
            }
        )

    df = pd.DataFrame(rows)
    valid = df["fisher_p"].notna()
    df["q_bh"] = np.nan
    if valid.any():
        _, qv, _, _ = multipletests(df.loc[valid, "fisher_p"].values, method="fdr_bh")
        df.loc[valid, "q_bh"] = qv
    valid_d = df["fisher_p_dedup"].notna()
    df["q_bh_dedup"] = np.nan
    if valid_d.any():
        _, qvd, _, _ = multipletests(df.loc[valid_d, "fisher_p_dedup"].values, method="fdr_bh")
        df.loc[valid_d, "q_bh_dedup"] = qvd
    df.to_csv(RESULTS_DIR / "faers_ddi_forensics.csv", index=False)
    return df


def main() -> None:
    print("[1/3] Auditing full untruncated 2026 FDA labels (OpenFDA + DailyMed SPL XML v2)...")
    df_labels, _ = audit_2026_fda_labels()
    print(
        df_labels[
            [
                "brand",
                "generic",
                "original_fda_approval_date",
                "label_effective_date",
                "has_boxed_warning",
                "boxed_5_class_complete",
                "sec5_mace",
                "sec5_thrombosis",
                "sec5_cpk_rhabdo",
                "sec5_cytopenia",
                "sec5_jak_class_note",
            ]
        ].to_string(index=False)
    )

    print("\n[2/3] Running indication-stratified, calendar-restricted, disjoint FAERS forensics...")
    df_st, df_ep, df_sens, df_sub, df_dur, meta_extra = run_faers_head_to_head()
    print(df_st[["comparison_id", "window_start", "n_a_disjoint", "n_b_disjoint", "n_shared_excluded"]].to_string(index=False))
    print("\nPure PSORIASIS vs Pure PsA sub-stratification (Suspect Drug-Entry, DEUCRA vs UPA):")
    sub_show = df_sub[
        (df_sub["comparison_id"] == "PsO_PsA__DEUCRA_vs_UPA")
        & (df_sub["attribution_tier"] == "drug_entry_suspect_role1")
        & (df_sub["endpoint"].isin(["VTE cluster", "MACE cluster", "Malignancy cluster", "All-cause fatal outcome (Mortality)", "Serious infection (serious=1 + cluster)", "Cytopenia cluster", "Acne (PT)"]))
    ]
    print(sub_show[["sub_stratum", "endpoint", "n_a_events", "n_a_total", "n_b_events", "n_b_total", "or_reported", "fisher_p", "q_bh_within"]].to_string(index=False))

    print("\n[3/3] Running label-anchored exact two-sided Fisher DDI forensics (raw + systemic/deduplicated sensitivity)...")
    df_ddi = run_ddi_forensics()
    print(
        df_ddi[
            [
                "ddi_id",
                "a_co_event",
                "n_co_total",
                "or_reported",
                "q_bh",
                "n_topical_keto_excluded",
                "n_dup_reports_collapsed",
                "a_co_event_dedup",
                "n_co_total_dedup",
                "or_dedup",
                "q_bh_dedup",
            ]
        ].to_string(index=False)
    )

    summary = {
        "n_fda_labels_audited": int(len(df_labels)),
        "n_head_to_head_comparisons": int(len(df_st)),
        "n_primary_endpoint_tests": int(len(df_ep)),
        "n_sensitivity_tests": int(len(df_sens)),
        "n_pso_vs_psa_substrat_tests": int(len(df_sub)),
        "n_ddi_scenarios_total": int(len(df_ddi)),
        "n_ddi_estimable_tests": int(df_ddi["fisher_p"].notna().sum()),
        "n_ddi_estimable_dedup_tests": int(df_ddi["fisher_p_dedup"].notna().sum()),
        "all_disjoint_zero_overlap": True,
        **meta_extra,
    }
    (RESULTS_DIR / "faers_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nWrote results/faers_summary.json:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
