#!/usr/bin/env python3
"""Merge one COMPAS-Agent run's traces/results into a reusable history pack."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_swebench_history_pack import build_pack


def _candidate_sig(row: dict) -> str:
    return json.dumps(row.get("candidate") or {}, sort_keys=True, ensure_ascii=True)


def _row_key(group_id: str, row: dict) -> tuple[str, str, str, str, str]:
    return (
        str(row.get("setup_key") or ""),
        group_id,
        str(row.get("problem_id") or ""),
        str(row.get("source_kind") or ""),
        _candidate_sig(row),
    )


def _empty_pack(setup_key: str) -> dict:
    return {
        "schema_version": 1,
        "setup_key": setup_key,
        "created_by": os.path.basename(__file__),
        "by_group": {},
        "counts": {},
    }


def _read_pack(path: Path, setup_key: str) -> dict:
    if not path.exists():
        return _empty_pack(setup_key)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _empty_pack(setup_key)
    if not isinstance(payload, dict):
        return _empty_pack(setup_key)
    payload.setdefault("schema_version", 1)
    payload.setdefault("setup_key", setup_key)
    payload.setdefault("by_group", {})
    if not isinstance(payload.get("by_group"), dict):
        payload["by_group"] = {}
    return payload


def _merge_pack(existing: dict, incoming: dict, setup_key: str) -> dict:
    merged_by_group: dict[str, list[dict]] = {}
    seen: set[tuple[str, str, str, str, str]] = set()

    for payload in (existing, incoming):
        by_group = payload.get("by_group") if isinstance(payload, dict) else {}
        if not isinstance(by_group, dict):
            continue
        for group_id, rows in by_group.items():
            if not isinstance(rows, list):
                continue
            out = merged_by_group.setdefault(str(group_id), [])
            for row in rows:
                if not isinstance(row, dict):
                    continue
                if setup_key and not row.get("setup_key"):
                    row = dict(row)
                    row["setup_key"] = setup_key
                key = _row_key(str(group_id), row)
                if key in seen:
                    continue
                seen.add(key)
                out.append(row)

    return {
        "schema_version": 1,
        "setup_key": setup_key or existing.get("setup_key") or incoming.get("setup_key") or "",
        "created_by": os.path.basename(__file__),
        "updated_by": os.path.basename(__file__),
        "by_group": merged_by_group,
        "counts": {group: len(rows) for group, rows in merged_by_group.items()},
    }


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def update_history_pack(
    *,
    result_root: Path,
    history_pack: Path,
    setup_key: str,
    default_instruction: str = "",
    temperature: float = 1.0,
    top_p: float = 1.0,
    frequency_penalty: float = 0.0,
) -> dict:
    args = SimpleNamespace(
        result_root=[str(result_root)],
        setup_key=setup_key,
        group_id="difficulty_Easy__type_all",
        default_instruction=default_instruction,
        temperature=temperature,
        top_p=top_p,
        frequency_penalty=frequency_penalty,
    )
    incoming = build_pack(args)
    existing = _read_pack(history_pack, setup_key)
    merged = _merge_pack(existing, incoming, setup_key)
    _write_atomic(history_pack, merged)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Update a COMPAS SWE-bench history pack from one run.")
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--history-pack", required=True)
    parser.add_argument("--setup-key", required=True)
    parser.add_argument("--default-instruction", default="")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    args = parser.parse_args()

    merged = update_history_pack(
        result_root=Path(args.result_root),
        history_pack=Path(args.history_pack),
        setup_key=args.setup_key,
        default_instruction=args.default_instruction,
        temperature=args.temperature,
        top_p=args.top_p,
        frequency_penalty=args.frequency_penalty,
    )
    total = sum(merged.get("counts", {}).values())
    print(f"updated history pack: {args.history_pack} rows={total} groups={merged.get('counts', {})}")


if __name__ == "__main__":
    main()
