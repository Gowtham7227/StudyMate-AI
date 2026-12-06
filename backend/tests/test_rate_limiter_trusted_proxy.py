import ipaddress
import pytest
from unittest.mock import MagicMock
from starlette.requests import Request

from backend.app.config import (
    ConfigurationError,
    get_trusted_proxy_networks,
    validate_config,
)
from backend.app.api.rate_limiter import (
    RateLimiter,
    resolve_client_ip,
    _strip_port,
)

def make_mock_request(
    client_host: str = None,
    headers: dict = None,
) -> Request:
    """Helper to construct a mock Starlette Request with client host and headers."""
    req = MagicMock(spec=Request)
    if client_host is not None:
        req.client = MagicMock()
        req.client.host = client_host
    else:
        req.client = None
    req.headers = headers or {}
    return req

# ============================================================================
# 1. Port Stripping Unit Tests
# ============================================================================

def test_strip_port_ipv4_and_ipv6():
    # Plain IPv4
    assert _strip_port("192.0.2.1") == "192.0.2.1"
    # IPv4 with port
    assert _strip_port("192.0.2.1:8080") == "192.0.2.1"
    # Plain IPv6
    assert _strip_port("2001:db8::1") == "2001:db8::1"
    # Bracketed IPv6 with port
    assert _strip_port("[2001:db8::1]:8080") == "2001:db8::1"
    # Bracketed IPv6 without port
    assert _strip_port("[2001:db8::1]") == "2001:db8::1"
    # Loopback IPv6
    assert _strip_port("::1") == "::1"
    assert _strip_port("[::1]:443") == "::1"

# ============================================================================
# 2. Configuration & Validation Tests
# ============================================================================

def test_trusted_proxies_empty_by_default(monkeypatch):
    monkeypatch.delenv("TRUSTED_PROXY_IPS", raising=False)
    networks = get_trusted_proxy_networks()
    assert networks == []

def test_trusted_proxies_parsed_correctly():
    raw = "10.0.0.1, 192.168.1.0/24, 2001:db8::/32"
    networks = get_trusted_proxy_networks(raw)
    assert len(networks) == 3
    assert ipaddress.ip_network("10.0.0.1/32") in networks
    assert ipaddress.ip_network("192.168.1.0/24") in networks
    assert ipaddress.ip_network("2001:db8::/32") in networks

def test_universal_catch_all_rejected_ipv4():
    with pytest.raises(ConfigurationError) as exc_info:
        get_trusted_proxy_networks("0.0.0.0/0")
    assert "Universal catch-all network" in str(exc_info.value)

def test_universal_catch_all_rejected_ipv6():
    with pytest.raises(ConfigurationError) as exc_info:
        get_trusted_proxy_networks("::/0")
    assert "Universal catch-all network" in str(exc_info.value)

def test_invalid_cidr_raises_configuration_error():
    with pytest.raises(ConfigurationError) as exc_info:
        get_trusted_proxy_networks("not-a-valid-ip-or-cidr")
    assert "Invalid IP address or CIDR range" in str(exc_info.value)

def test_validate_config_catches_invalid_proxy_syntax(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "invalid_cidr_syntax/99")
    with pytest.raises(ConfigurationError):
        validate_config(raise_error=True)

# ============================================================================
# 3. Direct Connection & Missing Client Tests
# ============================================================================

def test_direct_request_no_forwarded_header():
    req = make_mock_request(client_host="198.51.100.25")
    resolved = resolve_client_ip(req, trusted_networks=[])
    assert resolved == "198.51.100.25"

def test_missing_request_client_returns_unknown():
    req = make_mock_request(client_host=None, headers={"x-forwarded-for": "203.0.113.1"})
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "unknown"

def test_malformed_direct_peer_falls_back_safely():
    req = make_mock_request(client_host="malformed_peer_host")
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "malformed_peer_host"

# ============================================================================
# 4. Untrusted Direct Peer Tests (Spoofing Prevention)
# ============================================================================

def test_spoofed_header_untrusted_peer_ignored():
    # Public peer directly attempts to spoof X-Forwarded-For
    req = make_mock_request(
        client_host="198.51.100.25",
        headers={"x-forwarded-for": "203.0.113.199"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    # Header MUST be completely ignored; peer IP is used
    assert resolved == "198.51.100.25"

# ============================================================================
# 5. Right-to-Left Trust-Chain Resolution Tests
# ============================================================================

def test_attacker_fake_ip_appended_by_proxy_resolves_real_client():
    """
    Attacker at 203.0.113.199 sends 'X-Forwarded-For: 1.1.1.1'.
    Trusted proxy at 10.0.0.1 appends attacker's IP:
    'X-Forwarded-For: 1.1.1.1, 203.0.113.199'.
    Right-to-left traversal must stop at 203.0.113.199 (first untrusted hop),
    completely ignoring the fake 1.1.1.1.
    """
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "1.1.1.1, 203.0.113.199"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "203.0.113.199"

def test_single_trusted_proxy_hop_success():
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "203.0.113.50"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "203.0.113.50"

def test_multiple_trusted_proxies_walks_chain():
    """
    Architecture: Client (203.0.113.50) -> ALB (10.0.0.1) -> Ingress (172.16.0.5) -> App.
    Header: 'X-Forwarded-For: 203.0.113.50, 10.0.0.1'.
    Direct peer: 172.16.0.5.
    Both 10.0.0.0/24 and 172.16.0.0/16 are trusted.
    Right-to-left walk steps over 10.0.0.1 (trusted) and halts at 203.0.113.50 (untrusted).
    """
    req = make_mock_request(
        client_host="172.16.0.5",
        headers={"x-forwarded-for": "203.0.113.50, 10.0.0.1"},
    )
    trusted = [
        ipaddress.ip_network("10.0.0.0/24"),
        ipaddress.ip_network("172.16.0.0/16"),
    ]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "203.0.113.50"

def test_untrusted_intermediate_proxy_stops_at_untrusted_intermediate():
    """
    Client (203.0.113.5) -> Untrusted Intermediate (198.51.100.99) -> Trusted Edge (10.0.0.1) -> App.
    Header: 'X-Forwarded-For: 203.0.113.5, 198.51.100.99'.
    Direct peer: 10.0.0.1 (trusted).
    Traversal encounters 198.51.100.99. Because 198.51.100.99 is untrusted,
    traversal must stop immediately and NOT trust 203.0.113.5.
    """
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "203.0.113.5, 198.51.100.99"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "198.51.100.99"

def test_all_trusted_hops_falls_back_to_direct_peer():
    """If all hops in X-Forwarded-For are trusted proxies, fall back to direct peer."""
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "10.0.0.2, 10.0.0.3"},
    )
    trusted = [ipaddress.ip_network("10.0.0.0/24")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "10.0.0.1"

# ============================================================================
# 6. Malformed & Header Edge Case Tests
# ============================================================================

def test_malformed_chain_entry_falls_back_to_direct_peer():
    """Malformed entry in chain during traversal safely aborts to direct peer."""
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "203.0.113.50, malicious_payload;drop table"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "10.0.0.1"

def test_empty_and_whitespace_forwarded_header():
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "   , ,  "},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "10.0.0.1"

# ============================================================================
# 7. IPv6 and Port Notation Tests
# ============================================================================

def test_ipv6_client_behind_ipv6_trusted_proxy():
    req = make_mock_request(
        client_host="2001:db8::1",
        headers={"x-forwarded-for": "2607:f8b0:4005:805::200e"},
    )
    trusted = [ipaddress.ip_network("2001:db8::/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "2607:f8b0:4005:805::200e"

def test_bracketed_ipv6_with_port_in_forwarded_header():
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "[2001:db8::abcd]:8443"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "2001:db8::abcd"

def test_ipv4_with_port_in_forwarded_header():
    req = make_mock_request(
        client_host="10.0.0.1",
        headers={"x-forwarded-for": "203.0.113.88:9000"},
    )
    trusted = [ipaddress.ip_network("10.0.0.1/32")]
    resolved = resolve_client_ip(req, trusted_networks=trusted)
    assert resolved == "203.0.113.88"


# ============================================================================
# 8. Full FastAPI Rate Limiter Integration Test
# ============================================================================

@pytest.mark.asyncio
async def test_full_rate_limiter_call_with_trusted_proxy_isolation(db_session, monkeypatch):
    """
    Test that RateLimiter properly isolates distinct client IPs coming through
    the same trusted proxy, and blocks a client exceeding its quota while allowing
    other clients through the same proxy.
    """
    trusted_proxy_ip = "10.0.0.1"
    limiter = RateLimiter(
        key_prefix="test_proxy_iso",
        limit=2,
        window_seconds=60,
        trusted_proxies=[ipaddress.ip_network(f"{trusted_proxy_ip}/32")],
    )

    req_client_a = make_mock_request(
        client_host=trusted_proxy_ip,
        headers={"x-forwarded-for": "203.0.113.10"},
    )
    req_client_b = make_mock_request(
        client_host=trusted_proxy_ip,
        headers={"x-forwarded-for": "203.0.113.20"},
    )

    # 1. Client A consumes its 2 requests
    await limiter(req_client_a, db=db_session)
    await limiter(req_client_a, db=db_session)

    # 2. Client A's 3rd request MUST raise HTTP 429
    with pytest.raises(Exception) as exc_info:
        await limiter(req_client_a, db=db_session)
    assert exc_info.value.status_code == 429
    assert "Rate limit exceeded" in exc_info.value.detail

    # 3. Client B through the SAME proxy must succeed (isolated rate limit bucket)
    await limiter(req_client_b, db=db_session)
