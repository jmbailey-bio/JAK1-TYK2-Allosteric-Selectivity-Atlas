"""Offline unit test suite for hardened OpenFDA fetch_json, fetch_all_records, and safe_fisher_2x2."""

from __future__ import annotations

import io
import json
import math
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import importlib.util

_spec = importlib.util.spec_from_file_location("openfda_mod", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


class _DummyResp:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_DummyResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _http_err(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.fda.gov/drug/event.json?search=test",
        code=code,
        msg=f"HTTP {code}",
        hdrs={},
        fp=io.BytesIO(body.encode("utf-8")),
    )


def test_01_valid_payload_returns_dict(tmp_path: Path) -> None:
    payload = {"meta": {"results": {"total": 2}}, "results": [{"id": 1}, {"id": 2}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(payload)):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=ok", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 2
    assert len(out["results"]) == 2


def test_02_http_404_not_found_no_matches_returns_zero(tmp_path: Path) -> None:
    err = _http_err(404, json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=empty", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 0
    assert out["results"] == []
    assert out["_openfda_not_found"] is True


def test_03_http_404_endpoint_not_found_raises() -> None:
    err = _http_err(404, json.dumps({"error": {"code": "ENDPOINT_NOT_FOUND", "message": "No such endpoint"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
            mod.fetch_json("https://api.fda.gov/drug/bad.json", min_sleep_s=0)


def test_04_http_404_unparseable_body_raises() -> None:
    err = _http_err(404, "<html>404 Not Found</html>")
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="unparseable"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_05_http_503_with_not_found_body_raises_not_zero() -> None:
    err = _http_err(503, json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="HTTP 503"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", retries=0, min_sleep_s=0)


def test_06_meta_null_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": None, "results": []})):
        with pytest.raises(RuntimeError, match="meta"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_07_results_null_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": 0}}, "results": None})):
        with pytest.raises(RuntimeError, match="results"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_08_list_root_payload_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp([{"id": 1}])):
        with pytest.raises(RuntimeError, match="non-dict"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_09_bool_total_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": True}}, "results": []})):
        with pytest.raises(RuntimeError, match="invalid meta.results.total"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_10_negative_total_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": -5}}, "results": []})):
        with pytest.raises(RuntimeError, match="invalid meta.results.total"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_11_top_level_error_object_in_200_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"error": {"code": "BAD_REQUEST", "message": "oops"}})):
        with pytest.raises(RuntimeError, match="error object"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_12_retries_exhausted_raises() -> None:
    err = _http_err(429, "rate limit")
    with mock.patch("urllib.request.urlopen", side_effect=[err, err]):
        with mock.patch("time.sleep", return_value=None):
            with pytest.raises(RuntimeError, match="HTTP 429"):
                mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", retries=1, min_sleep_s=0)


def test_13_pagination_truncation_100_of_125_raises_and_does_not_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "trunc.json"
    p1 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]}
    p2 = {"meta": {"results": {"total": 125}}, "results": []}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="truncated"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=100, min_sleep_s=0)
    assert not cache_file.exists()


def test_14_pagination_125_multipage_completes_and_caches(tmp_path: Path) -> None:
    cache_file = tmp_path / "full125.json"
    p1 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]}
    p2 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100, 125)]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=100, min_sleep_s=0)
    assert len(recs) == 125
    assert cache_file.exists()


def test_15_pagination_exceeding_max_records_raises() -> None:
    p1 = {"meta": {"results": {"total": 30000}}, "results": [{"id": 1}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(p1)):
        with pytest.raises(RuntimeError, match="exceeds max_records"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", max_records=25000, min_sleep_s=0)


def test_16_safe_fisher_zero_zero_returns_nan() -> None:
    res = mod.safe_fisher_2x2(0, 100, 0, 200)
    assert math.isnan(res["or_reported"])
    assert math.isnan(res["proportion_ratio"])
    assert res["or_method"] == "undefined_zero_margin"


def test_17_safe_fisher_zero_exposed_reports_raw_zero_and_ha_tag() -> None:
    res = mod.safe_fisher_2x2(0, 500, 25, 475)
    assert res["or_raw"] == 0.0
    assert res["proportion_ratio"] == 0.0
    assert res["or_method"] == "OR_HA_zero_exposed"
    assert res["or_reported"] > 0 and res["fisher_p"] < 1e-6


def test_18_safe_fisher_zero_unexposed_labels_ha_continuity_corrected() -> None:
    res = mod.safe_fisher_2x2(15, 485, 0, 500)
    assert res["or_method"] == "OR_HA_continuity_corrected"
    assert math.isfinite(res["or_reported"]) and res["or_reported"] > 10.0


def test_19_record_projector_shrinks_pages_without_truncation(tmp_path: Path) -> None:
    cache_file = tmp_path / "proj.json"
    p1 = {"meta": {"results": {"total": 3}}, "results": [{"safetyreportid": "1", "junk": "x" * 1000}, {"safetyreportid": "2", "junk": "y" * 1000}]}
    p2 = {"meta": {"results": {"total": 3}}, "results": [{"safetyreportid": "3", "junk": "z" * 1000}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        recs = mod.fetch_all_records(
            "https://api.fda.gov/drug/event.json?search=x",
            cache_file=cache_file,
            page_size=2,
            min_sleep_s=0,
            record_projector=lambda r: {"safetyreportid": r["safetyreportid"]},
        )
    assert [r["safetyreportid"] for r in recs] == ["1", "2", "3"]
    assert all("junk" not in r for r in recs)


def test_20_gzip_http_404_not_found_returns_zero(tmp_path: Path) -> None:
    import gzip

    gz_body = gzip.compress(json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}).encode("utf-8"))
    err = urllib.error.HTTPError(
        url="https://api.fda.gov/drug/event.json?search=empty_gz",
        code=404,
        msg="HTTP 404",
        hdrs={},
        fp=io.BytesIO(gz_body),
    )
    with mock.patch("urllib.request.urlopen", side_effect=err):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=empty_gz", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 0
    assert out["_openfda_not_found"] is True


def test_21_pagination_duplicate_safetyreportid_rejected_and_not_cached(tmp_path: Path) -> None:
    cache_file = tmp_path / "dup_sid.json"
    p1 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "10"}, {"safetyreportid": "11"}]}
    p2 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "11"}, {"safetyreportid": "12"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="duplicate safetyreportid"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0)
    assert not cache_file.exists()


def test_22_pagination_changing_total_mid_stream_rejected_and_not_cached(tmp_path: Path) -> None:
    cache_file = tmp_path / "drift_total.json"
    p1 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "1"}, {"safetyreportid": "2"}]}
    p2 = {"meta": {"results": {"total": 5}}, "results": [{"safetyreportid": "3"}, {"safetyreportid": "4"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="changed mid-pagination"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0)
    assert not cache_file.exists()


def test_23_total_zero_with_nonempty_results_rejected(tmp_path: Path) -> None:
    cache_file = tmp_path / "zero_nonempty.json"
    bad = {"meta": {"results": {"total": 0}}, "results": [{"safetyreportid": "1"}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(bad)):
        with pytest.raises(RuntimeError, match="total=0 with"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=10, min_sleep_s=0)
    assert not cache_file.exists()


def test_24_cache_bool_expected_total_rejected(tmp_path: Path) -> None:
    cache_file = tmp_path / "bool_cache.json"
    # Python treats True == 1; cache loader MUST reject bool expected_total and re-fetch live!
    cache_file.write_text(json.dumps({"expected_total": True, "records": [{"safetyreportid": "stale"}]}), encoding="utf-8")
    live = {"meta": {"results": {"total": 2}}, "results": [{"safetyreportid": "fresh1"}, {"safetyreportid": "fresh2"}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(live)):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=10, min_sleep_s=0)
    assert [r["safetyreportid"] for r in recs] == ["fresh1", "fresh2"]


def test_25_safe_fisher_method_label_log_wald_ci_exact_fisher_p() -> None:
    res = mod.safe_fisher_2x2(10, 90, 20, 80)
    assert res["or_method"] == "sample_or_log_wald_ci_exact_fisher_p"
    assert res["ci95_low"] < res["or_reported"] < res["ci95_high"]


def test_26_systemic_ketoconazole_filter_and_cluster_dedup() -> None:
    rec_topical = {
        "patient": {
            "drug": [
                {"medicinalproduct": "NIZORAL", "drugdosageform": "SHAMPOO", "drugadministrationroute": "061", "openfda": {"generic_name": ["KETOCONAZOLE"]}}
            ],
            "reaction": [{"reactionmeddrapt": "PNEUMONIA"}],
        }
    }
    rec_oral = {
        "patient": {
            "drug": [
                {"medicinalproduct": "KETOCONAZOLE", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {"generic_name": ["KETOCONAZOLE"]}}
            ],
            "reaction": [{"reactionmeddrapt": "PNEUMONIA"}],
        }
    }
    rec_oral_nizoral = {
        "patient": {
            "drug": [
                {"medicinalproduct": "NIZORAL", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {"generic_name": ["KETOCONAZOLE"]}}
            ],
            "reaction": [{"reactionmeddrapt": "PNEUMONIA"}],
        }
    }
    rec_oral_nizoral_brand_only = {
        "patient": {
            "drug": [
                {"medicinalproduct": "NIZORAL", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {}}
            ],
            "reaction": [{"reactionmeddrapt": "PNEUMONIA"}],
        }
    }
    rec_unspec_nizoral_brand_only = {
        "patient": {
            "drug": [
                {"medicinalproduct": "NIZORAL", "openfda": {}}
            ],
            "reaction": [{"reactionmeddrapt": "PNEUMONIA"}],
        }
    }
    ok_t, exc_t = mod._record_has_systemic_codrug(rec_topical, ["KETOCONAZOLE", "CLARITHROMYCIN"])
    assert (ok_t, exc_t) == (False, True)
    ok_o, exc_o = mod._record_has_systemic_codrug(rec_oral, ["KETOCONAZOLE", "CLARITHROMYCIN"])
    assert (ok_o, exc_o) == (True, False)
    ok_on, exc_on = mod._record_has_systemic_codrug(rec_oral_nizoral, ["KETOCONAZOLE", "CLARITHROMYCIN"])
    assert (ok_on, exc_on) == (True, False)
    ok_onb, exc_onb = mod._record_has_systemic_codrug(rec_oral_nizoral_brand_only, ["KETOCONAZOLE", "CLARITHROMYCIN"])
    assert (ok_onb, exc_onb) == (True, False)
    ok_unb, exc_unb = mod._record_has_systemic_codrug(rec_unspec_nizoral_brand_only, ["KETOCONAZOLE", "CLARITHROMYCIN"])
    assert (ok_unb, exc_unb) == (False, True)
    # Production DDI query expression aligns with route filter by including brand-only NIZORAL when KETOCONAZOLE is listed
    expr_keto = mod.build_ddi_codrug_expr(["CLARITHROMYCIN", "KETOCONAZOLE"])
    assert 'patient.drug.medicinalproduct:"NIZORAL"' in expr_keto
    expr_other = mod.build_ddi_codrug_expr(["ASPIRIN", "CLOPIDOGREL"])
    assert "NIZORAL" not in expr_other

    # Patient-cluster deduplicator collapses duplicate Canadian multi-manufacturer submissions
    dup_recs = [
        {"occurcountry": "CA", "patient": {"patientonsetage": "70", "patientsex": "2", "reaction": [{"reactionmeddrapt": "ANAEMIA"}, {"reactionmeddrapt": "ARTHRALGIA"}, {"reactionmeddrapt": "FATIGUE"}]}},
        {"occurcountry": "CA", "patient": {"patientonsetage": "70", "patientsex": "2", "reaction": [{"reactionmeddrapt": "ANAEMIA"}, {"reactionmeddrapt": "ARTHRALGIA"}, {"reactionmeddrapt": "FATIGUE"}]}},
        {"occurcountry": "US", "patient": {"patientonsetage": "55", "patientsex": "1", "reaction": [{"reactionmeddrapt": "NAUSEA"}]}},
    ]
    out = mod._deduplicate_patient_clusters(dup_recs, {"ANAEMIA"})
    assert out["n_clusters"] == 2 and out["a_clusters"] == 1 and out["n_collapsed"] == 1 and out["max_cluster_size"] == 2



