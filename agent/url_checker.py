"""Inspect URL syntax only; this module never performs network requests."""

from __future__ import annotations

import ipaddress
from typing import Any
from urllib.parse import urlsplit


MAX_URL_LENGTH = 2_048


def inspect_url_structure(url: str | None) -> dict[str, Any]:
    if url is None or not url.strip():
        return {
            "provided": False,
            "syntax_valid": False,
            "host": None,
            "scheme": None,
            "port": None,
            "contains_userinfo": False,
            "host_is_ip_address": False,
            "uses_punycode": False,
            "structural_notes": ["No URL was supplied for structure checking."],
            "network_accessed": False,
        }
    if len(url) > MAX_URL_LENGTH:
        raise ValueError(f"URL must be at most {MAX_URL_LENGTH} characters.")
    if any(ord(character) < 32 or ord(character) == 127 for character in url):
        raise ValueError("URL contains control characters.")

    try:
        parsed = urlsplit(url.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        return {
            "provided": True,
            "syntax_valid": False,
            "host": None,
            "scheme": None,
            "port": None,
            "contains_userinfo": False,
            "host_is_ip_address": False,
            "uses_punycode": False,
            "structural_notes": [f"URL structure could not be parsed: {exc}"],
            "network_accessed": False,
        }

    scheme = parsed.scheme.lower()
    syntax_valid = bool(host and scheme in {"http", "https"})
    notes: list[str] = []
    if scheme not in {"http", "https"}:
        notes.append("Only HTTP and HTTPS URL structures are recognized.")
    if not host:
        notes.append("The URL has no hostname.")
    if parsed.username is not None or parsed.password is not None:
        notes.append("The URL contains user information before the hostname.")
    if scheme == "http":
        notes.append("The URL uses HTTP rather than HTTPS.")
    try:
        ipaddress.ip_address(host or "")
        host_is_ip = True
        notes.append("The hostname is an IP address rather than a domain name.")
    except ValueError:
        host_is_ip = False
    uses_punycode = bool(host and "xn--" in host.lower())
    if uses_punycode:
        notes.append("The hostname contains an internationalized punycode label.")
    if port is not None and port not in {80, 443}:
        notes.append("The URL specifies a non-default port.")
    if not notes:
        notes.append(
            "No structural anomaly was identified by these limited checks; this does not establish that the website is trustworthy."
        )
    return {
        "provided": True,
        "syntax_valid": syntax_valid,
        "host": host[:253] if host else None,
        "scheme": scheme or None,
        "port": port,
        "contains_userinfo": parsed.username is not None or parsed.password is not None,
        "host_is_ip_address": host_is_ip,
        "uses_punycode": uses_punycode,
        "structural_notes": notes,
        "network_accessed": False,
    }
