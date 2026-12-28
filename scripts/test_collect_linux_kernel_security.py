#!/usr/bin/env python3
"""Unit tests for collect_linux_kernel_security request building (no network).

Run with:  python3 scripts/test_collect_linux_kernel_security.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import collect_linux_kernel_security as nvd  # noqa: E402

CPE = "cpe:2.3:o:linux:linux_kernel:*:*:*:*:*:*:*:*"
START = "2022-01-01T00:00:00.000"
END = "2022-12-31T23:59:59.999"
KEY = "super-secret-nvd-key-1234"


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


if __name__ == "__main__":
    unittest.main()
