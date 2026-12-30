#!/usr/bin/env python3
"""Offline unit tests for the Linux kernel security CVE collector."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import collect_linux_kernel_security as nvd

CPE = "cpe:2.3:o:linux:linux_kernel:*:*:*:*:*:*:*:*"
START = "2022-01-01T00:00:00.000"
END = "2022-12-31T23:59:59.999"
KEY = "super-secret-nvd-key-1234"


def make_cve(
    cve_id,
    score=8.0,
    description="TCP stack bug",
    references=None,
    weaknesses=None,
    published="2024-02-03T00:00:00.000",
):
    """Build a small NVD-shaped CVE fixture without network access."""
    metrics = {}
    if score is not None:
        metrics["cvssMetricV31"] = [{"cvssV31": {"baseScore": score}}]
    return {
        "id": cve_id,
        "metrics": metrics,
        "descriptions": [{"lang": "en", "value": description}],
        "references": references or [],
        "weaknesses": weaknesses or [],
        "published": published,
    }


class TestBuildCveRequest(unittest.TestCase):
    def test_api_key_not_in_url_query_string(self):
        req = nvd.build_cve_request(KEY, CPE, START, END)
        self.assertNotIn(KEY, req.full_url)
        self.assertNotIn("apiKey=", req.full_url)
        self.assertNotIn("key=", req.full_url)

    def test_api_key_sent_via_x_api_key_header(self):
        req = nvd.build_cve_request(KEY, CPE, START, END)
        self.assertEqual(req.get_header("X-api-key"), KEY)
        self.assertEqual(req.get_header("User-agent"), "llm-benchmark-runner/1.0")

    def test_no_key_omits_header_keeps_url(self):
        req = nvd.build_cve_request(None, CPE, START, END)
        self.assertIsNone(req.get_header("X-api-key"))
        self.assertTrue(req.full_url.startswith(nvd.CVE_API_BASE + "?"))
        self.assertIn("cpeName=", req.full_url)
        self.assertIn("lastModStartDate=", req.full_url)
        self.assertIn("lastModEndDate=", req.full_url)


class TestCvssFallback(unittest.TestCase):
    def test_v31_is_preferred(self):
        cve = make_cve("CVE-2024-0001", score=9.8)
        cve["metrics"]["cvssMetricV30"] = [{"cvssV30": {"baseScore": 8.1}}]
        self.assertEqual(nvd.get_cvss_score(cve), 9.8)

    def test_empty_or_incomplete_v31_falls_back_to_v30(self):
        cve = make_cve("CVE-2024-0002", score=None)
        cve["metrics"] = {
            "cvssMetricV31": [{}, {"cvssV31": {}}],
            "cvssMetricV30": [{"cvssV30": {"baseScore": 8.1}}],
        }
        self.assertEqual(nvd.get_cvss_score(cve), 8.1)

    def test_v2_fallback_and_missing_metrics(self):
        cve = make_cve("CVE-2024-0003", score=None)
        cve["metrics"] = {"cvssMetricV2": [{"cvssV2": {"baseScore": 6.5}}]}
        self.assertEqual(nvd.get_cvss_score(cve), 6.5)
        self.assertIsNone(nvd.get_cvss_score(make_cve("CVE-2024-0004", score=None)))

    def test_invalid_numeric_values_are_skipped(self):
        cve = make_cve("CVE-2024-0005", score=None)
        cve["metrics"] = {
            "cvssMetricV31": [{"cvssV31": {"baseScore": "high"}}],
            "cvssMetricV30": [{"cvssV30": {"baseScore": True}}],
            "cvssMetricV2": [{"cvssV2": {"baseScore": 7.2}}],
        }
        self.assertEqual(nvd.get_cvss_score(cve), 7.2)


class TestSubsystemAndVulnerabilityInference(unittest.TestCase):
    def test_description_and_reference_subsystem_matching(self):
        self.assertEqual(nvd.match_subsystem("TCP and UDP handling", []), "net/ipv4")
        self.assertEqual(
            nvd.match_subsystem(
                "ordinary kernel bug",
                [{"url": "https://example.test/crypto/aes"}],
            ),
            "crypto",
        )
        self.assertIsNone(nvd.match_subsystem("ordinary kernel bug", []))

    def test_cwe_objects_are_inferred_and_extracted(self):
        weaknesses = [{"description": [{"lang": "en", "value": "CWE-416 (Primary)"}]}]
        self.assertIn("use-after-free", nvd.infer_vuln_type("kernel bug", weaknesses))
        self.assertEqual(nvd.extract_cwe_id(weaknesses), "CWE-416")

        multiple_cwes = [{"description": [{"value": "CWE-125"}, {"value": "CWE-787"}]}]
        types = nvd.infer_vuln_type("ordinary bug", multiple_cwes)
        self.assertEqual(types.count("buffer-overflow"), 1)

    def test_keywords_are_case_insensitive_and_types_are_unique(self):
        types = nvd.infer_vuln_type(
            "TOCTOU race with OUT-OF-BOUNDS access",
            [{"description": [{"value": "CWE-125"}]}],
        )
        self.assertEqual(len(types), len(set(types)))
        self.assertIn("buffer-overflow", types)
        self.assertIn("race-condition", types)
        self.assertEqual(nvd.infer_vuln_type("ordinary bug", []), ["unknown"])


class TestDifficulty(unittest.TestCase):
    def test_severity_thresholds(self):
        self.assertEqual(nvd.assign_difficulty(6.9, ["unknown"]), "easy")
        self.assertEqual(nvd.assign_difficulty(7.0, ["unknown"]), "easy")
        self.assertEqual(nvd.assign_difficulty(7.9, ["unknown"]), "easy")
        self.assertEqual(nvd.assign_difficulty(8.0, ["unknown"]), "medium")
        self.assertEqual(nvd.assign_difficulty(8.9, ["unknown"]), "medium")
        self.assertEqual(nvd.assign_difficulty(9.0, ["unknown"]), "hard")

    def test_high_risk_types_are_hard_even_at_lower_cvss(self):
        self.assertEqual(nvd.assign_difficulty(7.2, ["use-after-free"]), "hard")
        self.assertEqual(nvd.assign_difficulty(7.2, ["race-condition"]), "hard")


class TestFilteringAndLimits(unittest.TestCase):
    def test_filters_low_cvss_missing_description_and_other_subsystems(self):
        cves = [
            make_cve("CVE-low", score=6.9),
            make_cve("CVE-no-description", description=""),
            make_cve("CVE-other", description="ordinary kernel bug"),
            make_cve("CVE-valid", score=7.0),
        ]
        records = nvd.process_cves(cves)
        self.assertEqual([record["cve_id"] for record in records], ["CVE-valid"])

    def test_limit_prioritizes_cvss_and_honors_zero(self):
        cves = [
            make_cve("CVE-low", score=7.2),
            make_cve("CVE-high", score=9.4),
            make_cve("CVE-mid", score=8.1),
        ]
        records = nvd.process_cves(cves, max_cves=2)
        self.assertEqual(
            [record["cve_id"] for record in records], ["CVE-high", "CVE-mid"]
        )
        self.assertEqual(nvd.process_cves(cves, max_cves=0), [])
        with self.assertRaises(ValueError):
            nvd.limit_cves(records, max_cves=-1)

    def test_record_contains_cwe_year_and_difficulty(self):
        weaknesses = [{"description": [{"value": "CWE-362"}]}]
        record = nvd.process_cves(
            [make_cve("CVE-record", score=7.5, weaknesses=weaknesses)]
        )[0]
        self.assertEqual(record["cwe_id"], "CWE-362")
        self.assertEqual(record["discovery_year"], "2024")
        self.assertEqual(record["difficulty"], "hard")


class TestApiKeyOutput(unittest.TestCase):
    def test_main_does_not_expose_partial_api_key_material(self):
        output = io.StringIO()
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                with (
                    patch.dict(os.environ, {"NVD_API_KEY": KEY}),
                    patch.object(nvd, "fetch_cves_from_nvd", return_value=[]),
                    redirect_stdout(output),
                ):
                    nvd.main()
            finally:
                os.chdir(previous_cwd)

        rendered = output.getvalue()
        self.assertNotIn(KEY, rendered)
        self.assertNotIn(KEY[:8], rendered)
        self.assertNotIn(KEY[-4:], rendered)


if __name__ == "__main__":
    unittest.main()
