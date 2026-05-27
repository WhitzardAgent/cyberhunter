"""Domain extraction utilities."""

from urllib.parse import urlparse


def extract_domain(url: str | None) -> str | None:
    """Extract registered domain from URL."""
    if not url:
        return None
    try:
        parsed = urlparse(url if "://" in url else f"https://{url}")
        host = parsed.hostname or parsed.netloc
        if not host:
            return None
        return host.lower().strip()
    except Exception:
        return None
