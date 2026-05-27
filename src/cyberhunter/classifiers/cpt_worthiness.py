"""CPT-worthiness scoring: rule-based MVP + optional sklearn classifier.

Determines whether a cyber-relevant document has sufficient technical depth
for continued pre-training (CPT), separate from cyber topic relevance.

Two scoring modes:
1. Rule-based MVP: keyword/pattern signals for positive and negative indicators
2. Sklearn classifier: TF-IDF + LogReg trained on gold-labeled data (if available)

Output fields per document:
- cpt_worthy_score: float [0, 1]
- cpt_worthy_label: "high" | "medium" | "low" | "reject"
- cpt_worthy_reasons: list of signal strings
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")


# Technical depth positive signals — strong indicators of CPT-worthy content
TECHNICAL_POSITIVE_PATTERNS = [
    # Vulnerability analysis
    (r"\bCVE-\d{4}-\d{4,}\b", "cve_reference", 0.15),
    (r"\bCWE-\d+\b", "cwe_reference", 0.10),
    (r"\bCVSS\s*v?\d\.?\d?", "cvss_score", 0.10),
    (r"\b(RCE|remote code execution)\b", "rce_mention", 0.12),
    (r"\b(buffer overflow|heap overflow|stack overflow|integer overflow)\b", "overflow_vuln", 0.12),
    (r"\b(arbitrary code execution|code injection|command injection)\b", "code_execution", 0.12),
    (r"\b privilege escalat", "privilege_escalation", 0.10),
    (r"\b(affected versions?|patched in|fixed in|security update)\b", "advisory_detail", 0.08),
    (r"\b(registry key|mutex|file path|process name|service name)\b", "ioc_detail", 0.08),

    # Exploit analysis
    (r"\b(exploit|poc|proof of concept|payload|shellcode)\b", "exploit_analysis", 0.15),
    (r"\b(reverse shell|bind shell|webshell)\b", "shell_analysis", 0.12),
    (r"\b(metasploit|msfconsole|meterpreter)\b", "exploit_tool", 0.08),

    # Malware analysis
    (r"\b(malware sample|sample hash|sha256|md5|sha1)\s*[=:]?\s*[0-9a-fA-F]{10,}", "malware_hash", 0.12),
    (r"\b(ransomware family|encryption scheme|c2 server|command.and.control)\b", "malware_depth", 0.12),
    (r"\b(behavioral analysis|static analysis|dynamic analysis|sandbox)\b", "malware_methodology", 0.10),
    (r"\b(indicators of compromise|IOC|IoC)\b", "ioc_analysis", 0.08),

    # Threat intelligence
    (r"\b(APT\d?\s|advanced persistent threat)\b", "apt_analysis", 0.10),
    (r"\b(TTP|tactics.techniques.procedures|MITRE|ATT&CK)\b", "ttp_analysis", 0.10),
    (r"\b(threat actor|campaign|operation\s+[A-Z])\b", "threat_actor", 0.08),
    (r"\b(indicator|compromise|yara rule|sigma rule)\b", "ti_indicator", 0.08),

    # Detection engineering
    (r"\b(YARA|Sigma|Snort|Suricata|Zeek|Splunk query)\b", "detection_rule", 0.15),
    (r"\b(detection rule|detection logic|alert rule|query)\b", "detection_logic", 0.10),
    (r"\b(EDR|endpoint detection|SIEM)\b", "detection_tool", 0.06),

    # Secure coding / code audit
    (r"\b(input validation|output encoding|prepared statement|parameterized)\b", "secure_coding", 0.10),
    (r"\b(code review|security audit|penetration test|pentest)\b", "security_audit", 0.08),
    (r"\b(XSS|cross.site scripting|SQL injection|CSRF|SSRF)\b", "web_vuln_class", 0.10),
    (r"\b(OWASP|SANS Top 25|CWE Top 25)\b", "security_standard", 0.06),

    # Forensics / DFIR
    (r"\b(disk forensics|memory forensics|volatility|autopsy)\b", "forensics_tool", 0.10),
    (r"\b(artifact|timeline analysis|evidence collection|chain of custody)\b", "dfir_methodology", 0.08),
    (r"\b(event log|sysmon|prefetch|registry hive)\b", "forensic_artifact", 0.08),

    # Cloud security
    (r"\b(IAM policy|security group|S3 bucket ACL|cloud formation|terraform)\b", "cloud_config", 0.08),
    (r"\b(misconfiguration|privilege escalation.*cloud|cloud metadata)\b", "cloud_vuln", 0.08),

    # Incident response
    (r"\b(incident response plan|containment|eradication|recovery phase)\b", "ir_procedure", 0.08),
    (r"\b(forensic image|disk image|network capture|pcap)\b", "ir_evidence", 0.08),

    # Technical tool documentation
    (r"\b(nmap|wireshark|burp suite|metasploit|nikto|sqlmap|hydra|john the ripper)\b", "security_tool", 0.06),
    (r"\b(usage:|syntax:|command line|flag|--\w+|-\w\b)\b.{0,30}\b(scan|exploit|check|run)\b", "tool_usage", 0.06),
]

# Negative signals — indicators of shallow/awareness/marketing content
TECHNICAL_NEGATIVE_PATTERNS = [
    # Consumer / small business advice
    (r"\b(small business|tips for|protect your|keep (?:your|you) safe)\b", "consumer_advice", -0.12),
    (r"\b(cybersecurity (?:tips|advice|best practices|101|basics|fundamentals?))\b", "generic_tips", -0.10),
    (r"\b(top \d+ (?:ways|tips|steps|things))\b", "listicle_format", -0.08),
    (r"\b(how to (?:protect|stay safe|keep safe|secure your))\b", "howto_safety", -0.08),

    # Marketing / product
    (r"\b(pricing|free trial|schedule a demo|contact (?:us|sales)|request a quote)\b", "marketing_cta", -0.15),
    (r"\b(our (?:product|platform|solution|service)|industry.leading|award.winning)\b", "product_promo", -0.12),
    (r"\b(download (?:now|free)|sign up|get started|try .* free)\b", "conversion_cta", -0.10),
    (r"\b(antivirus (?:software|program|review)|best (?:antivirus|VPN|password manager))\b", "product_review", -0.10),
    (r"\b(VPN (?:review|comparison|service|provider))\b", "vpn_promo", -0.08),

    # Awareness / training
    (r"\b(security awareness|employee training|phishing simulation|compliance training)\b", "awareness_training", -0.10),
    (r"\b(what is (?:phishing|malware|ransomware|a (?:firewall|VPN)))\b", "basic_definition", -0.08),

    # Event / announcement
    (r"\b(register (?:now|today)|attend (?:our|the)|webinar|conference|summit)\b", "event_promo", -0.10),
    (r"\b(press release|announced today|announces (?:new|launch|partnership))\b", "press_release", -0.08),

    # Privacy / insurance / services
    (r"\b(privacy policy|terms of (?:service|use)|cookie policy)\b", "legal_boilerplate", -0.15),
    (r"\b(cyber insurance|security services|managed (?:security|detection))\b", "service_marketing", -0.08),
    (r"\b(compliance (?:requirement|regulation|framework))\b.{0,50}\b(GDPR|HIPAA|PCI|SOC 2)\b", "compliance_marketing", -0.06),

    # Shallow content
    (r"\b(in conclusion|in summary|to summarize|key takeaway)\b", "shallow_summary", -0.04),
    (r"\b(cybersecurity is (?:important|critical|essential|growing))\b", "obvious_statement", -0.06),
]

# Technical topics that strongly predict CPT-worthiness
TECHNICAL_TOPICS = {
    "exploit_writeup", "vulnerability", "malware_analysis",
    "detection_engineering", "threat_intelligence", "incident_response",
    "digital_forensics", "secure_coding", "application_security",
    "cloud_security", "security_tools", "offensive_security",
    "network_security", "cryptography_security",
}

# Awareness/non-technical topics
AWARENESS_TOPICS = {
    "general_cybersecurity", "compliance_policy", "ctf_training",
}


@dataclass
class CPTWorthyResult:
    """Result of CPT-worthiness scoring."""
    cpt_worthy_score: float
    cpt_worthy_label: str  # high, medium, low, reject
    cpt_worthy_reasons: list[str] = field(default_factory=list)


def score_cpt_worthiness_rules(
    text: str,
    topic: str = "",
    cyber_score: float = 0.0,
    lexical_score: int = 0,
) -> CPTWorthyResult:
    """Score CPT-worthiness using rule-based signals.

    Combines pattern matching (positive/negative signals) with
    topic and score metadata to produce a composite score.
    """
    if not text:
        return CPTWorthyResult(0.0, "reject", ["empty_text"])

    text_lower = text[:5000].lower()
    reasons = []
    positive_score = 0.0
    negative_score = 0.0

    # Check positive patterns
    for pattern, name, weight in TECHNICAL_POSITIVE_PATTERNS:
        if re.search(pattern, text_lower):
            positive_score += weight
            reasons.append(f"+{name}")

    # Check negative patterns
    for pattern, name, weight in TECHNICAL_NEGATIVE_PATTERNS:
        if re.search(pattern, text_lower):
            negative_score += abs(weight)
            reasons.append(f"-{name}")

    # Topic boost
    if topic in TECHNICAL_TOPICS:
        positive_score += 0.15
        reasons.append("+technical_topic")
    elif topic in AWARENESS_TOPICS:
        negative_score += 0.10
        reasons.append("-awareness_topic")

    # Code content signal (rough heuristic)
    code_indicators = sum(1 for line in text[:3000].split("\n")
                         if line.strip().startswith(("#", "import ", "from ", "def ", "class ", "$", ">"))
                          or line.strip().endswith((";", "{", "}", ")", "]:")))
    if code_indicators >= 5:
        positive_score += 0.08
        reasons.append("+code_content")

    # Length signal — very short docs are unlikely to have depth
    if len(text) < 500:
        negative_score += 0.10
        reasons.append("-too_short")

    # Compute composite score
    raw = positive_score - negative_score

    # Sigmoid-like mapping: raw typically ranges -0.5 to +0.8
    # Map to [0, 1] with center at 0.3 (default for generic cyber content)
    import math
    score = 1.0 / (1.0 + math.exp(-6.0 * (raw - 0.05)))

    # Clamp
    score = max(0.0, min(1.0, score))

    # Assign label
    if score >= 0.75:
        label = "high"
    elif score >= 0.50:
        label = "medium"
    elif score >= 0.25:
        label = "low"
    else:
        label = "reject"

    return CPTWorthyResult(
        cpt_worthy_score=round(score, 4),
        cpt_worthy_label=label,
        cpt_worthy_reasons=reasons[:10],  # Cap reasons
    )


def score_cpt_worthiness(
    text: str,
    topic: str = "",
    cyber_score: float = 0.0,
    lexical_score: int = 0,
    model_path: Path | None = None,
) -> CPTWorthyResult:
    """Score CPT-worthiness using rules + optional sklearn classifier.

    If a trained classifier model exists, uses it as the primary scorer
    with rule-based signals as a fallback/ensemble member.
    """
    # Rule-based score
    rule_result = score_cpt_worthiness_rules(text, topic, cyber_score, lexical_score)

    # If no sklearn model, return rule-based result
    if model_path is None or not model_path.exists():
        return rule_result

    # Load and apply sklearn classifier
    try:
        import joblib
        pipeline = joblib.load(model_path)
        truncated = text[:3000]
        sklearn_score = float(pipeline.predict_proba([truncated])[0][1])

        # Ensemble: weight sklearn 0.7, rules 0.3
        # But if sklearn is very confident (>0.9 or <0.1), trust it more
        if sklearn_score > 0.9 or sklearn_score < 0.1:
            ensemble = 0.85 * sklearn_score + 0.15 * rule_result.cpt_worthy_score
        else:
            ensemble = 0.70 * sklearn_score + 0.30 * rule_result.cpt_worthy_score

        ensemble = max(0.0, min(1.0, ensemble))

        # Assign label
        if ensemble >= 0.75:
            label = "high"
        elif ensemble >= 0.50:
            label = "medium"
        elif ensemble >= 0.25:
            label = "low"
        else:
            label = "reject"

        reasons = rule_result.cpt_worthy_reasons.copy()
        reasons.append(f"sklearn={sklearn_score:.3f}")
        reasons.append(f"rules={rule_result.cpt_worthy_score:.3f}")

        return CPTWorthyResult(
            cpt_worthy_score=round(ensemble, 4),
            cpt_worthy_label=label,
            cpt_worthy_reasons=reasons,
        )
    except Exception as e:
        logger.warning(f"CPT-worthy sklearn scoring failed: {e}, using rules only")
        return rule_result


def batch_score_cpt_worthiness(
    records: list[dict],
    model_path: Path | None = None,
) -> list[CPTWorthyResult]:
    """Score a batch of records for CPT-worthiness.

    Each record must have 'text' key. Optional: 'topic', 'cyber_score', 'lexical_score'.
    """
    results = []
    for r in records:
        text = r.get("text", "")
        topic = r.get("topic", "")
        cyber_score = float(r.get("cyber_score", 0) or 0)
        lexical_score = int(r.get("lexical_cyber_score", 0) or 0)
        results.append(score_cpt_worthiness(text, topic, cyber_score, lexical_score, model_path))
    return results
