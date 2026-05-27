"""Load and normalize the local cybersecurity seed corpus."""

import json
import logging
from pathlib import Path
from typing import Generator

from cyberhunter.schemas import SeedDocument
from cyberhunter.utils.domains import extract_domain
from cyberhunter.utils.hashing import sha256_str, make_doc_id
from cyberhunter.utils.text import (
    alpha_ratio,
    is_english,
    is_navigation_or_spam,
    normalize_whitespace,
    repeated_line_ratio,
)
from cyberhunter.utils.files import discover_files

logger = logging.getLogger("cyberhunter")


CATEGORY_MAP: dict[str, str] = {
    "vendor_advisory": "vulnerability",
    "vulnerability": "vulnerability",
    "cve": "vulnerability",
    "threat_intel": "threat_intelligence",
    "threat-intel": "threat_intelligence",
    "threat_intelligence": "threat_intelligence",
    "malware": "malware_analysis",
    "malware_analysis": "malware_analysis",
    "incident_response": "incident_response",
    "dfir": "digital_forensics",
    "forensics": "digital_forensics",
    "digital_forensics": "digital_forensics",
    "detection-engineering": "detection_engineering",
    "detection_engineering": "detection_engineering",
    "secure_coding": "secure_coding",
    "appsec": "application_security",
    "application_security": "application_security",
    "cloud_security": "cloud_security",
    "network_security": "network_security",
    "exploit": "exploit_writeup",
    "exploit_writeup": "exploit_writeup",
    "offensive": "offensive_security",
    "offensive_security": "offensive_security",
    "pentest": "offensive_security",
    "red_team": "offensive_security",
    "ctf": "ctf_training",
    "ctf_training": "ctf_training",
    "compliance": "compliance_policy",
    "compliance_policy": "compliance_policy",
    "crypto": "cryptography_security",
    "cryptography": "cryptography_security",
    "cryptography_security": "cryptography_security",
    "security_tools": "security_tools",
    "framework": "framework",
    "multiple": "general_cybersecurity",
    "general": "general_cybersecurity",
}

# Per-source minimum length overrides for code-heavy or structured sources.
SOURCE_MIN_LENGTH_OVERRIDES: dict[str, int] = {
    "gtfobins": 50,
    "lolbas": 50,
    "loldrivers": 50,
    "capa_rules": 50,
    "yara_rules": 50,
    "yara_rules_expanded": 50,
    "sigmahq": 50,
    "nuclei_templates": 50,
    "et_open_rules": 50,
    "detection_rules": 50,
    "metasploit": 50,
    "atomic_red_team": 50,
    "seclists": 50,
    "expku": 50,
    "misp_feeds": 50,
    "scadapass": 50,
    "the_zoo": 50,
    "cisa_kev": 50,
    "nvd_cve": 100,
    "osv": 100,
    "trickest_cve": 100,
    "gh_advisories": 100,
    "govuln": 100,
    "exploitdb": 100,
    "poc_in_github": 100,
}

# Source quality tiers for build-seed filtering.
SOURCE_QUALITY_TIERS: dict[str, list[str]] = {
    "high": [
        # Research blogs — authoritative English long-form content
        "unit42", "crowdstrike_blog", "kaspersky_securelist",
        "trail_of_bits", "portswigger_research", "google_project_zero",
        "wiz_research", "sentinelone_labs", "red_canary",
        "elastic_security", "trend_micro_research", "eset_welivesecurity",
        "qualys_blog", "rapid7", "cisco_talos", "netspi_blog",
        "sophos_news", "deepinstinct_blog", "trustedsec",
        "watchtowr_labs", "dark_reading", "krebs_on_security",
        "the_hacker_news", "bishop_fox", "specterops_blog",
        "cybereason_blog", "zdi_blog", "gh_security_lab",
        "akamai_blog", "outflank", "quarkslab",
        "claroty", "eclypsium", "netresec",
        "sonarsource", "tenable_tech_blog",
        # Knowledge bases & advisories
        "cloud_security_kb", "ai_security_kb", "crypto_privacy_kb",
        "apt_notes", "offensive_security_kb", "dfir_kb", "forensics_kb",
        "ics_ot_kb", "network_security_kb", "malware_analysis_kb",
        "reverse_engineering_kb", "offsec_kb", "vendor_advisories",
        "security_news_kb", "privacy_compliance_kb",
        "adobe_bulletins", "cisa_kev",
        "threat_hunter_playbook", "hacker_recipes",
        "cloud_audit", "cloud_security_scenarios",
        "microsoft_msrc", "apple_security", "mozilla_advisories",
        "vmware_security", "cisa_cybersecurity",
        # Frameworks & structured knowledge
        "mitre_attack_enterprise", "mitre_attack_ics", "mitre_capec",
        "nist_sp800", "cis_benchmarks",
        "atomic_red_team", "sigmahq", "detection_rules",
        "capa_rules", "yara_rules", "yara_rules_expanded",
        "et_open_rules", "nuclei_templates",
        "loldrivers", "lolbas", "gtfobins",
        "malwarebazaar", "threatfox", "urlhaus",
        # Offensive / pentest
        "hacktricks", "hacktricks_cloud", "ired_team",
        "pentest_book", "pentestreports",
        "payloads_all_the_things", "sql_injection_wiki",
        "vulhub", "cloudgoat", "kubernetes_goat",
        # Incident response & forensics
        "vcdb", "malware_traffic", "mordor_datasets",
        "evtx_attack_samples", "pcap_attack",
        "security_log_data",
        # Misc high-quality
        "defcon_slides", "security_conferences",
        "darknet_diaries", "security_now",
        "hackerone_hacktivity", "bug_bounty_kb",
        "llm_security", "jailbreak_bench",
        "web3_security", "crypto_attacks",
        "supply_chain_security", "social_engineering",
        "phishing_data", "ransomwatch",
        "hardware_security", "wireless_sdr",
        "game_security", "mobile_security",
    ],
    "medium": [
        # Structured vulnerability data (short entries)
        "nvd_cve", "osv", "trickest_cve", "exploitdb",
        "gh_advisories", "govuln", "poc_in_github",
        "metasploit", "github_security_md",
        # CTF (can be noisy)
        "ctftime", "ctf_wiki", "ctf_search", "oxdf",
        "pentesterlab", "pentester_land",
        # Reference lists
        "awesome_list", "awesome_web_security", "quick_reference",
        "skullsecurity", "liveoverflow",
        "seclists", "misp_feeds",
        # Chinese sources (filtered by language later)
        "secwiki", "seebug_deep", "seebug_paper", "kanxue",
        "secpulse", "secpulse_deep", "freebuf", "anquanke_deep",
        "tttang", "tttang_deep", "xz_aliyun", "peiqi_wiki",
        "kali_tools_zh", "cn_security_kb",
    ],
    "low": [
        "anquanke", "cert360", "cxsecurity",
        "infocon", "sample_10k",
    ],
}


def _get_allowed_sources(tiers: list[str]) -> set[str] | None:
    """Get set of allowed source names from tier list. Returns None if all tiers present (no filter)."""
    all_tiers = set(SOURCE_QUALITY_TIERS.keys())
    if set(tiers) == all_tiers:
        return None
    allowed = set()
    for tier in tiers:
        allowed.update(SOURCE_QUALITY_TIERS.get(tier, []))
    return allowed


def load_cyber_seed(
    root: str | Path,
    max_docs: int = 50000,
    source_tiers: list[str] | None = None,
    min_chars: int = 800,
    min_alpha: float = 0.35,
    max_repeated_lines: float = 0.30,
) -> Generator[SeedDocument, None, None]:
    """Load cyber seed documents from local corpus.

    Args:
        root: Path to cyber_cpt data directory.
        max_docs: Maximum documents to load.
        source_tiers: Quality tiers to include ("high", "medium", "low"). Default: ["high"].
        min_chars: Minimum character count for documents.
        min_alpha: Minimum alphabetic character ratio.
        max_repeated_lines: Maximum ratio of duplicate lines.
    """
    root = Path(root)
    seen_sha: set[str] = set()

    if source_tiers is None:
        source_tiers = ["high"]
    allowed_sources = _get_allowed_sources(source_tiers)

    # If root is a file, load it directly
    if root.is_file():
        yield from _load_jsonl_file(
            root, max_docs, seen_sha, min_chars, min_alpha, max_repeated_lines,
        )
        return

    skipped_by_tier = 0
    for fpath in sorted(discover_files(root, extensions={".jsonl"})):
        if len(seen_sha) >= max_docs:
            break

        # Source tier filter
        source_name = fpath.stem
        if allowed_sources is not None and source_name not in allowed_sources:
            skipped_by_tier += 1
            continue

        try:
            yield from _load_jsonl_file(
                fpath, max_docs - len(seen_sha), seen_sha,
                min_chars, min_alpha, max_repeated_lines,
            )
        except Exception as e:
            logger.warning(f"Failed to load {fpath}: {e}")
            continue

    if skipped_by_tier:
        logger.info(f"Skipped {skipped_by_tier} files not in source tiers: {source_tiers}")
    logger.info(f"Loaded {len(seen_sha)} cyber seed documents from {root}")


def _load_jsonl_file(
    fpath: Path,
    max_docs: int,
    seen_sha: set[str],
    min_chars: int = 800,
    min_alpha: float = 0.35,
    max_repeated_lines: float = 0.30,
) -> Generator[SeedDocument, None, None]:
    """Load documents from a single JSONL file."""
    source_name = fpath.stem
    # Per-source min length override
    effective_min_chars = SOURCE_MIN_LENGTH_OVERRIDES.get(source_name, min_chars)

    count = 0
    skipped_lang = 0
    skipped_short = 0
    skipped_alpha = 0
    skipped_repeat = 0
    skipped_spam = 0

    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if count >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = _extract_text(doc)
            if not text or len(text) < effective_min_chars:
                skipped_short += 1
                continue

            # Language check — English only
            if not is_english(text[:2000]):
                skipped_lang += 1
                continue

            text = normalize_whitespace(text)

            # Alpha ratio check
            ar = alpha_ratio(text)
            if ar < min_alpha:
                skipped_alpha += 1
                continue

            # Repeated line ratio check
            rlr = repeated_line_ratio(text)
            if rlr > max_repeated_lines:
                skipped_repeat += 1
                continue

            # Navigation / spam check
            if is_navigation_or_spam(text):
                skipped_spam += 1
                continue

            text_sha = sha256_str(text)
            if text_sha in seen_sha:
                continue
            seen_sha.add(text_sha)

            url = doc.get("url")
            category = _infer_category(doc)
            domain = extract_domain(url)

            yield SeedDocument(
                doc_id=make_doc_id(url, str(fpath), text_sha),
                text=text,
                text_sha256=text_sha,
                source_path=str(fpath),
                url=url,
                domain=domain,
                category=category,
                char_count=len(text),
            )
            count += 1

    skipped = skipped_lang + skipped_short + skipped_alpha + skipped_repeat + skipped_spam
    if skipped > 0:
        logger.debug(
            f"{source_name}: loaded {count}, skipped {skipped} "
            f"(lang={skipped_lang}, short={skipped_short}, alpha={skipped_alpha}, "
            f"repeat={skipped_repeat}, spam={skipped_spam})"
        )


def _extract_text(doc: dict) -> str:
    """Extract the best text field from a cyber seed document."""
    for field in ("markdown", "text", "content", "description", "raw_content"):
        val = doc.get(field)
        if val and isinstance(val, str) and len(val.strip()) > 50:
            return val
    return ""


def _infer_category(doc: dict) -> str:
    """Infer topic category from document metadata."""
    # Direct category field
    cat = doc.get("category", "")
    if cat and cat in CATEGORY_MAP:
        return CATEGORY_MAP[cat]
    if cat:
        cat_lower = cat.lower().replace("-", "_").replace(" ", "_")
        if cat_lower in CATEGORY_MAP:
            return CATEGORY_MAP[cat_lower]

    # Infer from tags, source, title
    tags = doc.get("tags", []) or []
    source = (doc.get("source") or "").lower()
    title = (doc.get("title") or "").lower()
    text = doc.get("description", "") or doc.get("markdown", "") or ""
    text_lower = text.lower()

    # Check tags
    for tag in tags:
        tag_lower = tag.lower().replace("-", "_").replace(" ", "_")
        if tag_lower in CATEGORY_MAP:
            return CATEGORY_MAP[tag_lower]

    # Keyword-based inference
    keywords_map = {
        "vulnerability": ["cve", "cwe", "cvss", "vulnerability", "advisory", "patch"],
        "threat_intelligence": ["threat actor", "apt", "intrusion", "ioc", "campaign"],
        "malware_analysis": ["malware", "ransomware", "trojan", "backdoor", "yara"],
        "incident_response": ["incident response", "dfir", "forensic"],
        "detection_engineering": ["sigma", "snort", "suricata", "detection rule", "edr"],
        "exploit_writeup": ["exploit", "poc", "proof of concept", "payload"],
        "offensive_security": ["penetration test", "red team", "metasploit", "kali"],
        "cloud_security": ["cloud security", "aws security", "azure security", "gcp"],
        "cryptography_security": ["cryptography", "encryption", "cipher", "hash collision"],
        "secure_coding": ["secure coding", "code review", "static analysis"],
    }
    combined = f"{source} {title} {text_lower[:2000]}"
    for category, kws in keywords_map.items():
        if any(kw in combined for kw in kws):
            return category

    return "general_cybersecurity"
