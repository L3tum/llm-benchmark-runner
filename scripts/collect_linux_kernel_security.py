#!/usr/bin/env python3
"""
Collect Linux kernel security CVEs for the benchmark dataset.

Queries the NVD API v2.0 for Linux kernel CVEs, filters by CVSS >= 7.0,
and focuses on specific subsystems (net/ipv4, crypto, net/ipv6, netfilter).

Usage:
    export NVD_API_KEY="your-api-key"
    python3 scripts/collect_linux_kernel_security.py

Output:
    data/linux_kernel_security.jsonl  (one JSON per line)

Note: This script collects basic CVE data. Manual enrichment with
git patch data and ground truth labels is recommended afterward.
"""

import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

CVE_API_BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"

# Target subsystems and their keywords for matching
SUBSYSTEM_KEYWORDS = {
    "net/ipv4": [
        "tcp",
        "ipv4",
        "ip_fragment",
        "ip_route",
        "inet_",
        "sock_",
        "net/ipv4",
        "tcp_sock",
        "udp",
    ],
    "net/ipv6": ["ipv6", "ip6_", "net/ipv6", "inet6"],
    "crypto": [
        "crypto",
        "ahash",
        "akcipher",
        "skcipher",
        "shash",
        "rfc4106",
        "rfc4309",
    ],
    "netfilter": [
        "netfilter",
        "nft_",
        "xt_",
        "nf_",
        "conntrack",
        "arp_tables",
        "ip_tables",
    ],
    "fs": ["vfs", "proc_", "sysfs", "tmpfs", "fat_", "nfs", "cifs", "ext4"],
}

# Vulnerability type keywords. All matching is case-insensitive.
VULN_TYPE_KEYWORDS = {
    "use-after-free": ["use-after-free", "uaf", "use after free", "kfree", "slab"],
    "buffer-overflow": [
        "buffer overflow",
        "out-of-bounds",
        "oob",
        "overflow",
        "bounds",
    ],
    "null-ptr-deref": [
        "null pointer",
        "null deref",
        "null dereference",
        "null ptr",
    ],
    "race-condition": [
        "race condition",
        "race",
        "time-of-check",
        "toctou",
        "concurrent",
    ],
    "info-leak": [
        "info leak",
        "information leak",
        "kernel info",
        "stack info",
        "leak",
    ],
    "refcount": ["refcount", "reference count", "put_", "get_", "ref_count"],
    "integer-overflow": ["integer overflow", "integer underflow", "overflow"],
}

CVSS_METRICS = (
    ("cvssMetricV31", "cvssV31"),
    ("cvssMetricV30", "cvssV30"),
    ("cvssMetricV2", "cvssV2"),
)

CWE_TO_TYPE = {
    "416": "use-after-free",
    "125": "buffer-overflow",
    "787": "buffer-overflow",
    "119": "buffer-overflow",
    "400": "resource-exhaustion",
    "415": "double-free",
    "190": "integer-overflow",
    "362": "race-condition",
    "200": "info-leak",
}
CWE_PATTERN = re.compile(r"CWE-(\d+)", re.IGNORECASE)


def build_cve_request(
    api_key: str | None,
    cpe_query: str,
    last_mod_start: str,
    last_mod_end: str,
    results_per_page: int = 2000,
) -> urllib.request.Request:
    """Build the NVD API v2.0 request for one CPE/time-window query.

    SECURITY (M-SEC3): the API key is sent in the `X-Api-Key` header
    (supported by NVD API 2.0) and never in the URL query string, so it
    cannot leak via proxy/server access logs, shell history, or `ps` output.
    """
    params = {
        "cpeName": cpe_query,
        "lastModStartDate": last_mod_start,
        "lastModEndDate": last_mod_end,
        "resultsPerPage": results_per_page,
    }
    query_str = urllib.parse.urlencode(params)
    url = f"{CVE_API_BASE}?{query_str}"
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "llm-benchmark-runner/1.0")
    if api_key:
        req.add_header("X-Api-Key", api_key)
    return req


def fetch_cves_from_nvd(
    api_key: str, start_year: int = 2022, end_year: int = 2025
) -> list[dict]:
    """Fetch Linux kernel CVEs from NVD API v2.0."""
    all_cves = []

    # Query for Linux kernel CVEs using CPE
    cpe_query = "cpe:2.3:o:linux:linux_kernel:*:*:*:*:*:*:*:*"

    for year in range(start_year, end_year + 1):
        last_mod_start = f"{year}-01-01T00:00:00.000"
        last_mod_end = f"{year}-12-31T23:59:59.999"

        req = build_cve_request(api_key, cpe_query, last_mod_start, last_mod_end)

        print(f"  Fetching CVEs for {year}...")

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())

            vulns = data.get("vulnerabilities", [])
            print(f"    Found {len(vulns)} vulnerabilities for {year}")
            all_cves.extend(vulns)

            # Rate limiting
            time.sleep(1)

        except urllib.error.HTTPError as e:
            if e.code == 403:
                print("    ERROR: API key invalid or rate limited. Waiting 10s...")
                time.sleep(10)
            elif e.code == 429:
                print("    ERROR: Rate limited. Waiting 30s...")
                time.sleep(30)
            else:
                print(f"    HTTP error {e.code}: {e.reason}")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            print(f"    Error fetching {year}: {e}")

    return all_cves


def get_cvss_score(cve_data: dict) -> float | None:
    """Return the best available CVSS score, falling back through v3.1/v3.0/v2.

    NVD occasionally includes an empty or incomplete metric entry. Skip those
    entries instead of returning ``None`` before trying the next version.
    """
    metrics = cve_data.get("metrics") or {}
    if not isinstance(metrics, dict):
        return None
    for metric_key, cvss_key in CVSS_METRICS:
        for metric in metrics.get(metric_key) or []:
            if not isinstance(metric, dict):
                continue
            cvss = metric.get(cvss_key) or {}
            if not isinstance(cvss, dict):
                continue
            score = cvss.get("baseScore")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                continue
            score = float(score)
            if math.isfinite(score):
                return score
    return None


def match_subsystem(description: str, references: list[dict]) -> str | None:
    """Match a CVE to a subsystem using its description, then its references."""
    searchable_text = [description.lower()]
    for reference in references:
        if isinstance(reference, dict):
            searchable_text.append(str(reference.get("url", "")).lower())

    for text in searchable_text:
        for subsystem, keywords in SUBSYSTEM_KEYWORDS.items():
            if any(keyword.lower() in text for keyword in keywords):
                return subsystem
    return None


def weakness_descriptions(weaknesses: list[dict]) -> list[str]:
    """Read NVD weakness values from both object and string representations."""
    values = []
    for weakness in weaknesses:
        if not isinstance(weakness, dict):
            continue
        for description in weakness.get("description") or []:
            if isinstance(description, dict):
                values.append(str(description.get("value", "")))
            else:
                values.append(str(description))
    return values


def infer_vuln_type(description: str, weaknesses: list[dict]) -> list[str]:
    """Infer unique vulnerability types from CWE IDs and description keywords."""
    cwe_ids = {
        match.group(1)
        for text in weakness_descriptions(weaknesses)
        for match in CWE_PATTERN.finditer(text)
    }
    types = []
    for cwe_id, vulnerability_type in CWE_TO_TYPE.items():
        if cwe_id in cwe_ids and vulnerability_type not in types:
            types.append(vulnerability_type)

    desc_lower = description.lower()
    for vulnerability_type, keywords in VULN_TYPE_KEYWORDS.items():
        if vulnerability_type not in types and any(
            keyword.lower() in desc_lower for keyword in keywords
        ):
            types.append(vulnerability_type)

    return types or ["unknown"]


def extract_cwe_id(weaknesses: list[dict]) -> str:
    """Return the first CWE ID in NVD's description objects."""
    for text in weakness_descriptions(weaknesses):
        match = CWE_PATTERN.search(text)
        if match:
            return f"CWE-{match.group(1)}"
    return "CWE-Unknown"


def assign_difficulty(cvss_score: float, vuln_types: list[str]) -> str:
    """Assign easy/medium/hard from severity and high-risk vulnerability types."""
    if cvss_score >= 9.0 or any(
        vulnerability_type in vuln_types
        for vulnerability_type in ("use-after-free", "race-condition")
    ):
        return "hard"
    if cvss_score >= 8.0:
        return "medium"
    return "easy"


def english_description(cve_data: dict) -> str:
    """Extract the English description, if one is present."""
    for description in cve_data.get("descriptions") or []:
        if isinstance(description, dict) and description.get("lang") == "en":
            return str(description.get("value") or "")
    return ""


def limit_cves(records: list[dict], max_cves: int = 50) -> list[dict]:
    """Keep at most ``max_cves`` records, prioritizing higher CVSS scores."""
    if max_cves < 0:
        raise ValueError("max_cves must be non-negative")
    if len(records) <= max_cves:
        return records
    return sorted(records, key=lambda record: record["cvss_score"], reverse=True)[
        :max_cves
    ]


def process_cves(cves: list[dict], max_cves: int = 50) -> list[dict]:
    """Filter NVD entries and build benchmark records in a testable unit."""
    filtered = []
    for cve_data in cves:
        cvss = get_cvss_score(cve_data)
        if cvss is None or cvss < 7.0:
            continue

        description = english_description(cve_data)
        if not description:
            continue
        subsystem = match_subsystem(description, cve_data.get("references") or [])
        if subsystem is None:
            continue

        weaknesses = cve_data.get("weaknesses") or []
        vuln_types = infer_vuln_type(description, weaknesses)
        published = str(cve_data.get("published") or "")
        year_match = re.match(r"^(\d{4})", published)
        discovery_year = year_match.group(1) if year_match else "unknown"

        filtered.append(
            {
                "cve_id": cve_data.get("id", ""),
                "cvss_score": cvss,
                "subsystem": subsystem,
                "title": description[:200],
                "description": description,
                "cwe_id": extract_cwe_id(weaknesses),
                "vuln_type": vuln_types[0],
                "vuln_types": vuln_types,
                "affected_function": "",  # To be filled manually
                "affected_file": "",  # To be filled manually
                "base_commit": "",  # To be filled manually
                "fix_commit": "",  # To be filled manually
                "vuln_code_context": "",  # To be filled manually
                "fix_patch": "",  # To be filled manually
                "discovery_year": discovery_year,
                "task_type": "vulnerability_identification",
                "difficulty": assign_difficulty(cvss, vuln_types),
                "ground_truth": {
                    "has_vulnerability": True,
                    "vuln_types": vuln_types,
                    "affected_variables": [],  # To be filled manually
                    "root_cause_keywords": vuln_types,
                },
            }
        )

    return limit_cves(filtered, max_cves)


def main():
    api_key = os.environ.get("NVD_API_KEY")
    if not api_key:
        print("ERROR: NVD_API_KEY environment variable not set.")
        print(
            "Get a free API key at: https://nvd.nist.gov/developers/request-an-api-key"
        )
        sys.exit(1)

    print("Collecting Linux kernel security CVEs...")
    print("  API key: supplied through the X-Api-Key header (not displayed)")

    all_cves = fetch_cves_from_nvd(api_key)
    print(f"\nTotal CVEs fetched: {len(all_cves)}")

    filtered = process_cves(all_cves)
    subsystem_counts = Counter(record["subsystem"] for record in filtered)

    print(f"\nFiltered CVEs (CVSS >= 7.0, target subsystems): {len(filtered)}")
    print("Subsystem distribution:")
    for subsystem, count in sorted(subsystem_counts.items()):
        print(f"  {subsystem}: {count}")

    os.makedirs("data", exist_ok=True)
    output_path = "data/linux_kernel_security.jsonl"
    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.writelines(json.dumps(record) + "\n" for record in filtered)

    print(f"\nDataset written to: {output_path}")
    print(f"Total entries: {len(filtered)}")
    print("\nNext steps:")
    print(
        "  1. Manually enrich with git patch data (fix_commit, vuln_code_context, fix_patch)"
    )
    print("  2. Fill in affected_function, affected_file, and ground_truth fields")
    print("  3. Validate: 20-50 CVEs, CVSS >= 7.0, mix of net/ipv4 + crypto")


if __name__ == "__main__":
    main()
