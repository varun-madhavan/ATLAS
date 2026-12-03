from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from atlas.utils.pricing import (
    FALLBACK_PRICING,
    compute_cost_usd,
    fetch_and_cache_pricing,
    load_cached_pricing,
)


# ---------------------------------------------------------------------------
# compute_cost_usd
# ---------------------------------------------------------------------------

MOCK_PRICING = {
    "gpt-test": {
        "input_cost_per_token": 1e-6,   # $1.00 / 1M
        "output_cost_per_token": 4e-6,  # $4.00 / 1M
        "cache_read_input_token_cost": 0.25e-6,  # $0.25 / 1M
    },
    "gpt-4o": {
        "input_cost_per_token": 2.5e-6,
        "output_cost_per_token": 10e-6,
        "cache_read_input_token_cost": 1.25e-6,
    },
}


def test_compute_cost_usd_known_model_no_cache() -> None:
    # 1000 input (all non-cached), 500 output, 0 cached
    cost = compute_cost_usd("gpt-test", 1000, 500, 0, MOCK_PRICING)
    expected = 1000 * 1e-6 + 500 * 4e-6
    assert abs(cost - expected) < 1e-12


def test_compute_cost_usd_known_model_with_cache() -> None:
    # 1000 input total, 300 cached, 700 non-cached; 200 output
    cost = compute_cost_usd("gpt-test", 1000, 200, 300, MOCK_PRICING)
    expected = 700 * 1e-6 + 300 * 0.25e-6 + 200 * 4e-6
    assert abs(cost - expected) < 1e-12


def test_compute_cost_usd_all_cached_input() -> None:
    # All input tokens are cached
    cost = compute_cost_usd("gpt-test", 500, 100, 500, MOCK_PRICING)
    expected = 0 * 1e-6 + 500 * 0.25e-6 + 100 * 4e-6
    assert abs(cost - expected) < 1e-12


def test_compute_cost_usd_unknown_model() -> None:
    cost = compute_cost_usd("gpt-unknown-model-xyz", 1000, 500, 0, MOCK_PRICING)
    assert cost is None
    assert compute_cost_usd("gpt-unknown-model-xyz", 0, 0, 0, MOCK_PRICING) == 0.0


def test_compute_cost_usd_partial_rates() -> None:
    pricing = {"free-input": {"input_cost_per_token": 0.0}}
    assert compute_cost_usd("free-input", 1, 0, 0, pricing) == 0.0
    assert compute_cost_usd("free-input", 1, 1, 0, pricing) is None
    assert compute_cost_usd("free-input", 1, 0, 1, pricing) is None


def test_compute_cost_usd_provider_prefix_stripped() -> None:
    # "openai/gpt-4o" should resolve via the "gpt-4o" key
    cost_full = compute_cost_usd("openai/gpt-4o", 1000, 200, 0, MOCK_PRICING)
    cost_plain = compute_cost_usd("gpt-4o", 1000, 200, 0, MOCK_PRICING)
    assert cost_full == cost_plain
    assert cost_full > 0.0


def test_compute_cost_usd_zero_tokens() -> None:
    cost = compute_cost_usd("gpt-test", 0, 0, 0, MOCK_PRICING)
    assert cost == 0.0


# ---------------------------------------------------------------------------
# fetch_and_cache_pricing
# ---------------------------------------------------------------------------

def test_fetch_and_cache_pricing_writes_cache(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    fake_data = {"gpt-test": {"litellm_provider": "openai", "input_cost_per_token": 1e-6}}
    mock_response = MagicMock()
    mock_response.json.return_value = fake_data
    mock_response.raise_for_status.return_value = None

    with patch("httpx.get", return_value=mock_response) as mock_get:
        result = fetch_and_cache_pricing(tmp_path)

    mock_get.assert_called_once()
    assert result == fake_data
    cache_path = artifacts / "pricing_snapshot.json"
    assert cache_path.exists()
    assert json.loads(cache_path.read_text()) == fake_data


def test_fetch_and_cache_pricing_filters_to_openai_only(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    raw_response = {
        "gpt-4o": {"litellm_provider": "openai", "input_cost_per_token": 2.5e-6},
        "claude-3-5-sonnet": {"litellm_provider": "anthropic", "input_cost_per_token": 3e-6},
        "amazon.titan-text": {"litellm_provider": "bedrock", "input_cost_per_token": 1e-6},
        "sample_spec": {"mode": "chat"},  # no litellm_provider
    }
    mock_response = MagicMock()
    mock_response.json.return_value = raw_response
    mock_response.raise_for_status.return_value = None

    with patch("httpx.get", return_value=mock_response):
        result = fetch_and_cache_pricing(tmp_path)

    assert list(result.keys()) == ["gpt-4o"]
    assert json.loads((artifacts / "pricing_snapshot.json").read_text()) == result


def test_fetch_and_cache_pricing_cache_hit_skips_network(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    cached_data = {"gpt-cached": {"input_cost_per_token": 9e-6}}
    cache_path = artifacts / "pricing_snapshot.json"
    cache_path.write_text(json.dumps(cached_data))

    with patch("httpx.get") as mock_get:
        result = fetch_and_cache_pricing(tmp_path)

    mock_get.assert_not_called()
    assert result == cached_data


def test_fetch_and_cache_pricing_network_failure_returns_fallback(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()

    with patch("httpx.get", side_effect=Exception("network down")):
        result = fetch_and_cache_pricing(tmp_path)

    assert result == FALLBACK_PRICING
    # Cache file should NOT be written on failure
    assert not (artifacts / "pricing_snapshot.json").exists()


def test_fetch_and_cache_pricing_http_error_returns_fallback(tmp_path: Path) -> None:
    import httpx

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "404", request=MagicMock(), response=MagicMock()
    )

    with patch("httpx.get", return_value=mock_response):
        result = fetch_and_cache_pricing(tmp_path)

    assert result == FALLBACK_PRICING


# ---------------------------------------------------------------------------
# load_cached_pricing
# ---------------------------------------------------------------------------

def test_load_cached_pricing_no_file_returns_fallback(tmp_path: Path) -> None:
    result = load_cached_pricing(tmp_path)
    assert result == FALLBACK_PRICING


def test_load_cached_pricing_reads_existing_cache(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    cached_data = {"gpt-test-load": {"input_cost_per_token": 3e-6}}
    (artifacts / "pricing_snapshot.json").write_text(json.dumps(cached_data))

    result = load_cached_pricing(tmp_path)
    assert result == cached_data
