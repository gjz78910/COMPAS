"""Shared metric utilities for LiveCodeBench effectiveness experiment outputs.

This module centralizes:
- count inference from pass@1
- pass@k computation from (n_total, n_passed)
- avg@8 computation used by Metrics Protocol v2
- deterministic temp=0 fairness normalization for legacy rows
"""

from __future__ import annotations

import math
import re
from typing import Iterable


_TEMP_FROM_CONFIG_RE = re.compile(r"__t([0-9.]+)_p")


def _safe_float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    if not math.isfinite(result):
        return default
    return result


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def infer_n_passed(pass_at_1: float, n_total: int) -> int:
    """Infer integer successes from pass@1 and total samples."""
    if n_total <= 0:
        return 0
    value = _safe_float(pass_at_1, default=0.0)
    return int(max(0, min(n_total, round(value * n_total))))


def pass_at_k_from_counts(n_total: int, n_passed: int, k: int) -> float:
    """Chen et al. pass@k estimator from (n_total, n_passed)."""
    if n_total <= 0 or k <= 0:
        return 0.0
    c = int(max(0, min(n_total, n_passed)))
    if c <= 0:
        return 0.0
    if n_total - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= (n_total - c - i) / (n_total - i)
    return float(max(0.0, min(1.0, 1.0 - prod)))


def avg_at_8_from_counts(n_total: int, n_passed: int) -> float:
    """Metrics Protocol v2 avg@8.

    The reported avg@8 is "average pass@1 over 8 samples".
    With aggregate outcomes only, the unbiased estimate is the observed
    single-sample success rate n_passed / n_total.
    """
    if n_total <= 0:
        return 0.0
    c = int(max(0, min(n_total, n_passed)))
    return float(c / n_total)


def _is_temp_zero_row(row: dict) -> bool:
    """Best-effort check for deterministic temperature=0 rows."""
    if not isinstance(row, dict):
        return False

    # Explicit fields if present.
    if "temperature" in row:
        return abs(_safe_float(row.get("temperature"), default=1.0)) < 1e-12
    if "sampling_temperature" in row:
        return abs(_safe_float(row.get("sampling_temperature"), default=1.0)) < 1e-12

    # Parse from sampling_id/config_id patterns like "...__t0.0_p0.75_f0.0"
    for key in ("sampling_id", "config_id"):
        raw = row.get(key)
        if not isinstance(raw, str):
            continue
        m = _TEMP_FROM_CONFIG_RE.search(raw)
        if m is not None:
            return abs(_safe_float(m.group(1), default=1.0)) < 1e-12
    return False


def normalize_row_counts(
    row: dict,
    default_n_total: int = 10,
    deterministic_repeats: int = 10,
) -> dict:
    """Normalize one result row in-place for metric computation."""
    if not isinstance(row, dict):
        return row

    n_total = _safe_int(row.get("n_total"), default=default_n_total)
    if n_total <= 0:
        n_total = default_n_total

    # Legacy deterministic policy: if temp=0 and only one generated sample,
    # treat as repeated samples for fair cost/metric comparison.
    if n_total == 1 and deterministic_repeats > 1 and _is_temp_zero_row(row):
        n_total = deterministic_repeats

    if row.get("n_passed") is not None:
        n_passed = _safe_int(row.get("n_passed"), default=0)
    else:
        n_passed = infer_n_passed(row.get("pass_at_1", 0.0), n_total)

    n_passed = int(max(0, min(n_total, n_passed)))
    pass_at_1 = _safe_float(row.get("pass_at_1"), default=n_passed / n_total if n_total > 0 else 0.0)
    pass_at_1 = float(max(0.0, min(1.0, pass_at_1)))

    # Keep pass@1 consistent with counts after normalization.
    pass_at_1 = float(n_passed / n_total) if n_total > 0 else 0.0

    row["n_total"] = n_total
    row["n_passed"] = n_passed
    row["pass_at_1"] = pass_at_1
    return row


def attach_protocol_v2_metrics(
    rows: list[dict],
    default_n_total: int = 10,
    deterministic_repeats: int = 10,
) -> tuple[float, float, float, float]:
    """Attach per-row metrics and return mean pass@1/5/10 + avg@8."""
    if not rows:
        return 0.0, 0.0, 0.0, 0.0

    pass1_vals: list[float] = []
    pass5_vals: list[float] = []
    pass10_vals: list[float] = []
    avg8_vals: list[float] = []

    for row in rows:
        normalize_row_counts(
            row,
            default_n_total=default_n_total,
            deterministic_repeats=deterministic_repeats,
        )
        n_total = int(row["n_total"])
        n_passed = int(row["n_passed"])
        pass_at_1 = float(row["pass_at_1"])

        pass_at_5 = pass_at_k_from_counts(n_total, n_passed, 5)
        pass_at_10 = pass_at_k_from_counts(n_total, n_passed, 10)
        avg_at_8 = avg_at_8_from_counts(n_total, n_passed)

        row["pass_at_5"] = pass_at_5
        row["pass_at_10"] = pass_at_10
        row["avg_at_8"] = avg_at_8

        pass1_vals.append(pass_at_1)
        pass5_vals.append(pass_at_5)
        pass10_vals.append(pass_at_10)
        avg8_vals.append(avg_at_8)

    n = len(rows)
    return (
        float(sum(pass1_vals) / n),
        float(sum(pass5_vals) / n),
        float(sum(pass10_vals) / n),
        float(sum(avg8_vals) / n),
    )


def mean_or_zero(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))
