"""Build phase-2 history pack (difficulty+type) from aggregated eval records."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Iterable, Optional

from src.compas_offline_core import DIFFICULTY_ORDER
from src.costing import estimate_cost_usd, model_price_info
from src.data import load_livecodebench_all
from src.templates import ZERO_SHOT_INSTRUCTION

_VALID_DIFFICULTIES = set(DIFFICULTY_ORDER)
_TRUNCATED_PREFIXES = ("unction", "he following")


def _problem_type(problem) -> str:
    tt = str(getattr(problem, "test_type", "") or "").strip().lower()
    if tt in {"functional", "stdin"}:
        return tt
    return "functional" if getattr(problem, "starter_code", "") else "stdin"


def _difficulty_label(raw: str) -> str:
    return raw if raw in _VALID_DIFFICULTIES else "Medium"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "_", str(value or "").strip().lower())


def _load_prompt_maps(prompt_glob: str) -> tuple[dict[str, str], dict[str, str]]:
    hash_to_prefix: dict[str, str] = {}
    cfg_to_prefix: dict[str, str] = {}
    for path in glob.glob(prompt_glob, recursive=True):
        if path.endswith("prompt_library.json"):
            try:
                payload = json.load(open(path, "r", encoding="utf-8"))
            except Exception:
                continue
            if isinstance(payload, dict):
                for k, v in payload.items():
                    if isinstance(k, str) and isinstance(v, str):
                        hash_to_prefix[k] = v
        if path.endswith("config_registry.json"):
            try:
                payload = json.load(open(path, "r", encoding="utf-8"))
            except Exception:
                continue
            if isinstance(payload, dict):
                for cfg_id, row in payload.items():
                    if not isinstance(cfg_id, str) or not isinstance(row, dict):
                        continue
                    prefix = row.get("instruction_prefix")
                    if isinstance(prefix, str):
                        cfg_to_prefix[cfg_id] = prefix
    return hash_to_prefix, cfg_to_prefix


def _template_instruction(config_id: str) -> str:
    cid = str(config_id or "")
    if "__zero_shot__" in cid:
        return ZERO_SHOT_INSTRUCTION
    if "__few_shot__" in cid:
        return "Here are some example Python functions. Now write a Python function for the following task:"
    if "__chain_of_thought__" in cid:
        return (
            "Write a Python function that satisfies the following requirement. "
            "Think step by step silently about how to solve this problem. "
            "Then write the final Python code. Do not output your reasoning."
        )
    if "__structured_chain_of_thought__" in cid:
        return (
            "Write a Python function that satisfies the following requirement. "
            "First, plan your solution using sequence, branch, and loop structures "
            "(sequence: step1 then step2; branch: if condition then ... else ...; "
            "loop: for each element do ...). "
            "Do this planning silently, then write the final Python code. "
            "Do not output the plan text."
        )
    if "__self_planning__" in cid:
        return (
            "Write a Python function that satisfies the following requirement. "
            "First, decompose the problem into a list of subtasks. "
            "For each subtask, describe what it should accomplish. "
            "Do this decomposition silently, then implement the complete function. "
            "Do not output the subtask list."
        )
    return ""


def _is_valid_instruction(text: str) -> bool:
    raw = str(text or "").strip()
    if len(raw) < 20:
        return False
    return not any(raw.startswith(prefix) for prefix in _TRUNCATED_PREFIXES)


def _instruction_from_sources(
    config_id: str,
    hash_to_prefix: dict[str, str],
    cfg_to_prefix: dict[str, str],
) -> Optional[str]:
    template = _template_instruction(config_id)
    if template:
        return template
    raw = ""
    if config_id in cfg_to_prefix:
        raw = cfg_to_prefix[config_id]
    else:
        m = re.search(r"__ip([0-9a-f]{8})", config_id or "")
        if m:
            raw = hash_to_prefix.get(m.group(1), "")
    raw = str(raw or "").strip()
    if not _is_valid_instruction(raw):
        return None
    return raw


def _iter_dataset_records(dataset_path: str):
    with open(dataset_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                yield row


def _iter_dataset_rows(dataset_path: str, dataset_glob: str):
    seen: set[str] = set()
    if dataset_path:
        abspath = os.path.abspath(dataset_path)
        if os.path.exists(abspath):
            seen.add(abspath)
            yield from _iter_dataset_records(abspath)
    if dataset_glob:
        for path in sorted(glob.glob(dataset_glob, recursive=True)):
            abspath = os.path.abspath(path)
            if abspath in seen:
                continue
            seen.add(abspath)
            if os.path.isfile(abspath):
                yield from _iter_dataset_records(abspath)


def _parse_sampling_from_config_id(config_id: str) -> tuple[float | None, float | None, float | None]:
    m = re.search(r"__t([-0-9.]+)_p([-0-9.]+)_f([-0-9.]+)", config_id or "")
    if not m:
        return None, None, None
    try:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    except Exception:
        return None, None, None


def _parse_sampling_from_row(row: dict) -> tuple[float | None, float | None, float | None]:
    try:
        t = row.get("temperature")
        p = row.get("top_p")
        f = row.get("frequency_penalty")
        if t is None or p is None or f is None:
            return None, None, None
        return float(t), float(p), float(f)
    except Exception:
        return None, None, None


def _is_candidate_config(config_id: str) -> bool:
    return "__phase2__" in config_id or "__zero_shot__single_pass__" in config_id


def _load_problem_meta_by_id(target_problem_ids: set[str]) -> dict[str, dict[str, str]]:
    if not target_problem_ids:
        return {}
    pid_meta: dict[str, dict[str, str]] = {}
    for split in ("release_v6", "release_v5", "release_v1", "v2"):
        try:
            problems = load_livecodebench_all(split)
        except Exception:
            continue
        for problem in problems:
            pid = str(getattr(problem, "problem_id", "") or "")
            if pid in target_problem_ids and pid not in pid_meta:
                pid_meta[pid] = {
                    "difficulty": _difficulty_label(str(getattr(problem, "difficulty", "") or "Medium")),
                    "test_type": _problem_type(problem),
                }
        if len(pid_meta) >= len(target_problem_ids):
            break
    return pid_meta


def _build_group_counts(pid_meta: dict[str, dict[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for meta in pid_meta.values():
        counts[f"difficulty_{meta['difficulty']}__type_{meta['test_type']}"] += 1
    return counts


def _expected_groups(group_counts: Counter[str]) -> set[str]:
    return {gid for gid, count in group_counts.items() if int(count) > 0}


def validate_pack_payload(
    payload: dict[str, Any],
    *,
    expected_groups: Optional[set[str]] = None,
) -> dict[str, Any]:
    by_group = payload.get("by_group") if isinstance(payload, dict) else {}
    if not isinstance(by_group, dict):
        by_group = {}
    invalid_rows = 0
    total_rows = 0
    top1_by_group: dict[str, dict[str, Any]] = {}
    for gid, rows in by_group.items():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                invalid_rows += 1
                continue
            total_rows += 1
            instruction = str(row.get("instruction") or "")
            has_sampling = all(isinstance(row.get(key), (int, float)) for key in ("temperature", "top_p", "frequency_penalty"))
            if not _is_valid_instruction(instruction) or not has_sampling:
                invalid_rows += 1
        if rows and isinstance(rows[0], dict):
            top1_by_group[gid] = {
                "config_id": str(rows[0].get("config_id") or ""),
                "test_pass_ratio": float(rows[0].get("test_pass_ratio", 0.0) or 0.0),
                "temperature": float(rows[0].get("temperature", 0.0) or 0.0),
                "top_p": float(rows[0].get("top_p", 0.0) or 0.0),
                "frequency_penalty": float(rows[0].get("frequency_penalty", 0.0) or 0.0),
            }
    present_groups = {g for g, rows in by_group.items() if isinstance(rows, list) and rows}
    expected_groups = set(expected_groups or set())
    missing_groups = sorted(expected_groups - present_groups) if expected_groups else []
    return {
        "ok": invalid_rows == 0,
        "total_rows": int(total_rows),
        "invalid_rows": int(invalid_rows),
        "present_groups": sorted(present_groups),
        "missing_groups": missing_groups,
        "top1_by_group": top1_by_group,
    }


def build_pack(
    *,
    dataset_path: str,
    dataset_glob: str,
    output_path: str,
    model_id: str,
    top_k: int,
    prompt_glob: str,
    target_problem_ids: Optional[set[str]] = None,
    target_problem_meta: Optional[dict[str, dict[str, str]]] = None,
    source_split_label: str = "custom",
    extra_dataset_paths: Optional[list[str]] = None,
) -> dict[str, Any]:
    target_problem_ids = set(target_problem_ids or set())
    pid_meta = dict(target_problem_meta or {})
    if not pid_meta:
        if target_problem_ids:
            pid_meta = _load_problem_meta_by_id(target_problem_ids)
        else:
            problems = load_livecodebench_all("v2")
            for problem in problems:
                pid = str(getattr(problem, "problem_id", "") or "")
                pid_meta[pid] = {
                    "difficulty": _difficulty_label(str(getattr(problem, "difficulty", "") or "Medium")),
                    "test_type": _problem_type(problem),
                }
            target_problem_ids = set(pid_meta.keys())
            source_split_label = "v2"
    if not target_problem_ids:
        target_problem_ids = set(pid_meta.keys())

    hash_to_prefix, cfg_to_prefix = _load_prompt_maps(prompt_glob)
    sampling_by_config: dict[str, tuple[float, float, float]] = {}
    group_problem_counts = _build_group_counts(pid_meta)

    per_problem_config: dict[tuple[str, str, str], list[tuple[float, float, float]]] = defaultdict(list)
    support_by_cfg: Counter[tuple[str, str]] = Counter()

    all_rows: Iterable[dict]
    base_rows = list(_iter_dataset_rows(dataset_path=dataset_path, dataset_glob=dataset_glob))
    if extra_dataset_paths:
        extra_rows = []
        for extra_path in extra_dataset_paths:
            if os.path.isfile(extra_path):
                extra_rows.extend(list(_iter_dataset_records(extra_path)))
        all_rows = [*base_rows, *extra_rows]
    else:
        all_rows = base_rows

    for row in all_rows:
        pid = str(row.get("problem_id") or "")
        if pid not in target_problem_ids or pid not in pid_meta:
            continue
        mid = str(row.get("model_id") or "")
        if model_id and mid != model_id:
            continue
        config_id = str(row.get("config_id") or "")
        if not config_id or not _is_candidate_config(config_id):
            continue
        meta = pid_meta[pid]
        group_id = f"difficulty_{meta['difficulty']}__type_{meta['test_type']}"
        pass_ratio = float(row.get("pass_at_1", 0.0) or 0.0)
        tokens = float(row.get("tokens_total", 0.0) or 0.0)
        tokens_in = float(row.get("tokens_in_total", row.get("tokens_in", 0.0)) or 0.0)
        tokens_out = float(row.get("tokens_out_total", row.get("tokens_out", 0.0)) or 0.0)
        cost_usd = row.get("cost_usd")
        if cost_usd is None:
            cost_usd = estimate_cost_usd(mid, tokens_in, tokens_out)
        runtime_s = float(row.get("time_generation_s", 0.0) or 0.0)
        per_problem_config[(group_id, config_id, pid)].append(
            (pass_ratio, tokens, runtime_s, tokens_in, tokens_out, cost_usd)
        )
        support_by_cfg[(group_id, config_id)] += 1
        t_row, p_row, f_row = _parse_sampling_from_row(row)
        if t_row is not None and p_row is not None and f_row is not None and config_id not in sampling_by_config:
            sampling_by_config[config_id] = (t_row, p_row, f_row)

    grouped_agg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_group_cfg: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (group_id, config_id, pid), rows in per_problem_config.items():
        n = len(rows)
        mean_pass = sum(r[0] for r in rows) / n
        mean_tok = sum(r[1] for r in rows) / n
        mean_runtime = sum(r[2] for r in rows) / n
        mean_tokens_in = sum(r[3] for r in rows) / n
        mean_tokens_out = sum(r[4] for r in rows) / n
        cost_vals = [float(r[5]) for r in rows if r[5] is not None]
        mean_cost_usd = (sum(cost_vals) / len(cost_vals)) if cost_vals else None
        by_group_cfg[(group_id, config_id)].append(
            {
                "pid": pid,
                "mean_pass": mean_pass,
                "mean_tokens": mean_tok,
                "mean_runtime": mean_runtime,
                "mean_tokens_in": mean_tokens_in,
                "mean_tokens_out": mean_tokens_out,
                "mean_cost_usd": mean_cost_usd,
            }
        )

    dropped_invalid_instruction = 0
    dropped_missing_sampling = 0
    for (group_id, config_id), rows in by_group_cfg.items():
        n_unique_problems = len(rows)
        group_size = int(group_problem_counts.get(group_id, 0))
        if n_unique_problems <= 0 or group_size <= 0:
            continue
        t_val, p_val, f_val = _parse_sampling_from_config_id(config_id)
        if t_val is None or p_val is None or f_val is None:
            inferred_sampling = sampling_by_config.get(config_id)
            if inferred_sampling is not None:
                t_val, p_val, f_val = inferred_sampling
        if t_val is None or p_val is None or f_val is None:
            dropped_missing_sampling += 1
            continue

        instruction_text = _instruction_from_sources(config_id, hash_to_prefix, cfg_to_prefix)
        if instruction_text is None:
            dropped_invalid_instruction += 1
            continue

        pass_rate_unique_problem = sum(float(r["mean_pass"]) for r in rows) / n_unique_problems
        avg_tokens_unique_problem = sum(float(r["mean_tokens"]) for r in rows) / n_unique_problems
        avg_tokens_in_unique_problem = sum(float(r["mean_tokens_in"]) for r in rows) / n_unique_problems
        avg_tokens_out_unique_problem = sum(float(r["mean_tokens_out"]) for r in rows) / n_unique_problems
        avg_runtime_unique_problem = sum(float(r["mean_runtime"]) for r in rows) / n_unique_problems
        cost_vals = [float(r["mean_cost_usd"]) for r in rows if r.get("mean_cost_usd") is not None]
        avg_cost_usd_unique_problem = (sum(cost_vals) / len(cost_vals)) if cost_vals else None
        price_info = model_price_info(model_id)
        coverage = float(n_unique_problems) / float(group_size)
        grouped_agg[group_id].append(
            {
                "aggregate_over_group": True,
                "difficulty": group_id.split("__type_")[0].replace("difficulty_", "", 1),
                "test_type": group_id.split("__type_")[1],
                "config_id": config_id,
                "instruction": instruction_text,
                "temperature": float(t_val),
                "top_p": float(p_val),
                "frequency_penalty": float(f_val),
                "test_pass_ratio": float(pass_rate_unique_problem),
                "model_id": model_id,
                "tokens_in": float(avg_tokens_in_unique_problem),
                "tokens_out": float(avg_tokens_out_unique_problem),
                "tokens": float(avg_tokens_unique_problem),
                "cost_usd": avg_cost_usd_unique_problem,
                "input_price_per_1m": price_info["input_price_per_1m"],
                "output_price_per_1m": price_info["output_price_per_1m"],
                "price_missing": bool(price_info["price_missing"]),
                "runtime_s": float(avg_runtime_unique_problem),
                "cost_source": "usd" if avg_cost_usd_unique_problem is not None else "tokens",
                "cost_metric": "usd" if avg_cost_usd_unique_problem is not None else "tokens",
                "success": bool(pass_rate_unique_problem >= 0.999),
                "error_msg": "",
                "n_unique_problems": int(n_unique_problems),
                "group_size": int(group_size),
                "coverage": float(coverage),
                "pass_rate_unique_problem": float(pass_rate_unique_problem),
                "avg_tokens_unique_problem": float(avg_tokens_unique_problem),
                "avg_tokens_in_unique_problem": float(avg_tokens_in_unique_problem),
                "avg_tokens_out_unique_problem": float(avg_tokens_out_unique_problem),
                "avg_cost_usd_unique_problem": avg_cost_usd_unique_problem,
                "avg_runtime_unique_problem": float(avg_runtime_unique_problem),
                "support_count": int(support_by_cfg.get((group_id, config_id), 0)),
                # Store every problem_id this candidate has real per-problem
                # evidence for, not just the first 5 -- future runs draw a
                # tiny (6-8 item) random pool per group, so truncating this
                # to 5 out of what can be 20+ actually-solved problems badly
                # hurt the odds that any future pool overlaps with recorded
                # evidence, starving the seeding mechanism even for
                # genuinely proven (>99.9% pass) candidates.
                "representative_problem_ids": [str(r["pid"]) for r in rows],
            }
        )

    by_group: dict[str, list[dict[str, Any]]] = {}
    for difficulty in DIFFICULTY_ORDER:
        for test_type in ("functional", "stdin"):
            gid = f"difficulty_{difficulty}__type_{test_type}"
            rows = grouped_agg.get(gid, [])
            rows.sort(
                key=lambda r: (
                    -float(r.get("pass_rate_unique_problem", 0.0) or 0.0),
                    float(r.get("avg_tokens_unique_problem", 10**12) or 10**12),
                    float(r.get("avg_runtime_unique_problem", 10**12) or 10**12),
                    -int(r.get("support_count", 0) or 0),
                )
            )
            selected: list[dict[str, Any]] = []
            seen_cfg: set[str] = set()
            for row in rows:
                cfg = str(row.get("config_id") or "")
                if cfg in seen_cfg:
                    continue
                selected.append(row)
                seen_cfg.add(cfg)
                if len(selected) >= max(0, int(top_k)):
                    break
            by_group[gid] = selected

    payload = {
        "metadata": {
            "built_at": datetime.utcnow().isoformat() + "Z",
            "dataset_path": dataset_path,
            "dataset_glob": dataset_glob,
            "source_split": str(source_split_label or "custom"),
            "model_id": model_id,
            "top_k_per_group": int(top_k),
            "ranking_policy": "pass_rate_unique_problem desc, avg_tokens_unique_problem asc, avg_runtime_unique_problem asc, support_count desc",
            "prompt_glob": prompt_glob,
            "aggregate_mode": "full_set_by_group_config",
            "target_problem_count": int(len(target_problem_ids)),
            "expected_groups": sorted(_expected_groups(group_problem_counts)),
            "dropped_rows": {
                "invalid_instruction": int(dropped_invalid_instruction),
                "missing_sampling": int(dropped_missing_sampling),
            },
        },
        "by_group": by_group,
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"Wrote phase-2 history pack: {output_path}")
    return payload


def _print_validation_summary(summary: dict[str, Any]) -> None:
    print(
        "[Phase2-history] validation: "
        f"rows={summary['total_rows']}, invalid={summary['invalid_rows']}, "
        f"missing_groups={len(summary['missing_groups'])}, ok={summary['ok']}"
    )
    if summary["missing_groups"]:
        print(f"[Phase2-history] missing groups: {', '.join(summary['missing_groups'])}")
    for gid in sorted(summary["top1_by_group"]):
        row = summary["top1_by_group"][gid]
        print(
            f"[Phase2-history] top1 {gid}: {row['config_id']} "
            f"(pass={row['test_pass_ratio']:.3f}, t={row['temperature']}, p={row['top_p']}, f={row['frequency_penalty']})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build phase-2 full-set history pack from eval records")
    parser.add_argument("--dataset-path", type=str, default="")
    parser.add_argument("--dataset-glob", type=str, default="results/**/eval_dataset.jsonl")
    parser.add_argument("--output-path", type=str, default="results/seed_history/phase2_history_pack_v2.json")
    parser.add_argument("--model-id", type=str, default="deepseek-v4-flash")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--prompt-glob", type=str, default="results/**/compas_offline/*.json")
    parser.add_argument("--target-problem-ids", type=str, default="", help="Comma-separated problem IDs")
    parser.add_argument("--source-split-label", type=str, default="custom")
    parser.add_argument("--extra-dataset-paths", type=str, default="")
    args = parser.parse_args()
    target_problem_ids = {pid.strip() for pid in args.target_problem_ids.split(",") if pid.strip()}
    payload = build_pack(
        dataset_path=args.dataset_path,
        dataset_glob=args.dataset_glob,
        output_path=args.output_path,
        model_id=args.model_id,
        top_k=args.top_k,
        prompt_glob=args.prompt_glob,
        target_problem_ids=target_problem_ids,
        source_split_label=args.source_split_label,
        extra_dataset_paths=[p.strip() for p in args.extra_dataset_paths.split(",") if p.strip()],
    )
    expected_groups = set(payload.get("metadata", {}).get("expected_groups") or [])
    _print_validation_summary(validate_pack_payload(payload, expected_groups=expected_groups))


if __name__ == "__main__":
    main()
