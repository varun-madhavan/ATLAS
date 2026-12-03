from __future__ import annotations

import json
from pathlib import Path

LITELLM_PRICING_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)

# Minimal fallback used when the network fetch fails.
# Rates are per-token in USD.  Update if pricing changes significantly.
FALLBACK_PRICING: dict = {
    "gpt-5.5": {
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 3e-05,
        "cache_read_input_token_cost": 5e-07,
    },
}


def _pricing_cache_path(run_dir: Path) -> Path:
    return run_dir / "artifacts" / "pricing_snapshot.json"


def fetch_and_cache_pricing(run_dir: Path) -> dict:
    """Fetch live pricing from litellm's public JSON and cache it locally.

    On restart the cached file is reused (no second network call).
    If the fetch fails for any reason, returns FALLBACK_PRICING and logs a
    warning — the run is never blocked by a pricing lookup failure.
    """
    cache_path = _pricing_cache_path(run_dir)
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass  # corrupted cache — re-fetch below

    try:
        import httpx

        response = httpx.get(LITELLM_PRICING_URL, timeout=10.0, follow_redirects=True)
        response.raise_for_status()
        raw: dict = response.json()
        data = {
            k: v for k, v in raw.items()
            if isinstance(v, dict) and v.get("litellm_provider") == "openai"
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data), encoding="utf-8")
        return data
    except Exception as exc:
        print(
            f"[atlas] Warning: could not fetch pricing snapshot "
            f"({exc.__class__.__name__}: {exc}). Using fallback rates.",
            flush=True,
        )
        return FALLBACK_PRICING


def load_cached_pricing(run_dir: Path) -> dict:
    """Return the cached pricing snapshot without making a network call.

    Falls back to FALLBACK_PRICING if the cache file is absent or unreadable.
    Safe to call at terminal-report time.
    """
    cache_path = _pricing_cache_path(run_dir)
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return FALLBACK_PRICING


def compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int,
    pricing: dict,
) -> float | None:
    """Estimate spend in USD. A missing rate for billable tokens leaves it unknown."""
    entry = pricing.get(model)
    if entry is None:
        stripped = model.split("/", 1)[-1]
        if stripped != model:
            entry = pricing.get(stripped)

    counts = (
        (max(0, input_tokens - cached_tokens), "input_cost_per_token"),
        (cached_tokens, "cache_read_input_token_cost"),
        (output_tokens, "output_cost_per_token"),
    )
    total = 0.0
    for tokens, rate_name in counts:
        if tokens:
            rate = entry.get(rate_name) if entry else None
            if rate is None:
                return None
            total += tokens * rate
    return total
