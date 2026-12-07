"""Shared model-cost helpers for search, traces, and reflection."""

from __future__ import annotations

from typing import Optional

from src.config import MODEL_REGISTRY


def model_price_info(model_id: str) -> dict:
    """Return serializable price metadata for a model registry entry."""
    info = MODEL_REGISTRY.get(str(model_id or ""))
    input_price = getattr(info, "api_input_price_per_1m", None) if info else None
    output_price = getattr(info, "api_output_price_per_1m", None) if info else None
    return {
        "model_id": str(model_id or ""),
        "input_price_per_1m": float(input_price) if input_price is not None else None,
        "output_price_per_1m": float(output_price) if output_price is not None else None,
        "price_missing": input_price is None or output_price is None,
    }


def estimate_cost_usd(
    model_id: str,
    tokens_in: int | float | None,
    tokens_out: int | float | None,
) -> Optional[float]:
    """Estimate dollar cost from model prices and input/output token split."""
    price = model_price_info(model_id)
    if price["price_missing"]:
        return None
    try:
        in_tokens = max(0.0, float(tokens_in or 0.0))
        out_tokens = max(0.0, float(tokens_out or 0.0))
    except (TypeError, ValueError):
        return None
    return (
        in_tokens * float(price["input_price_per_1m"]) / 1_000_000.0
        + out_tokens * float(price["output_price_per_1m"]) / 1_000_000.0
    )


def cost_trace_fields(
    model_id: str,
    tokens_in: int | float | None,
    tokens_out: int | float | None,
    *,
    runtime_s: int | float | None = None,
    fallback_source: str = "tokens",
) -> dict:
    """Return cost fields to attach to evaluation traces/history rows."""
    try:
        in_tokens = int(float(tokens_in or 0))
    except (TypeError, ValueError):
        in_tokens = 0
    try:
        out_tokens = int(float(tokens_out or 0))
    except (TypeError, ValueError):
        out_tokens = 0
    cost_usd = estimate_cost_usd(model_id, in_tokens, out_tokens)
    fields = {
        "model_id": str(model_id or ""),
        "tokens_in": in_tokens,
        "tokens_out": out_tokens,
        "tokens": in_tokens + out_tokens,
        "cost_usd": cost_usd,
        "cost_source": "usd" if cost_usd is not None else fallback_source,
        "cost_metric": "usd" if cost_usd is not None else fallback_source,
    }
    fields.update(model_price_info(model_id))
    if runtime_s is not None:
        try:
            fields["runtime_s"] = float(runtime_s)
        except (TypeError, ValueError):
            pass
    return fields


def optimizer_cost_value(row: dict) -> tuple[Optional[float], str]:
    """Return the optimizer cost value and source, preferring dollars."""
    if not isinstance(row, dict):
        return None, "missing"
    cost_usd = row.get("cost_usd")
    if cost_usd is not None:
        try:
            return float(cost_usd), "usd"
        except (TypeError, ValueError):
            pass
    tokens = row.get("tokens")
    if tokens is not None:
        try:
            return float(tokens), str(row.get("cost_source") or "tokens")
        except (TypeError, ValueError):
            pass
    runtime_s = row.get("runtime_s")
    if runtime_s is not None:
        try:
            return float(runtime_s), "runtime_s"
        except (TypeError, ValueError):
            pass
    return None, "missing"
