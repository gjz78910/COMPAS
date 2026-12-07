"""Verify the raw configuration and outcome behind every supplementary case study.

Usage:
    python -m scripts.verify_case_studies
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/case_studies.json"


def _node(data: dict, path: str) -> dict:
    value: object = data
    for part in filter(None, path.split(".")):
        value = value[part]  # type: ignore[index]
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not identify an object")
    return value


def _find_problem(value: object, task_id: str) -> dict | None:
    if isinstance(value, dict):
        if value.get("problem_id") == task_id:
            return value
        for child in value.values():
            found = _find_problem(child, task_id)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_problem(child, task_id)
            if found is not None:
                return found
    return None


def validate(manifest: Path = MANIFEST) -> tuple[int, int]:
    """Return the number of cases and independently checked method rows."""
    spec = json.loads(manifest.read_text())
    checked = 0
    for case in spec["cases"]:
        for expected in case["rows"]:
            raw = json.loads((ROOT / expected["source"]).read_text())
            record = _find_problem(_node(raw, expected["node"]), case["task_id"])
            if record is None:
                raise ValueError(f"missing {case['task_id']} in {expected['source']}")
            if record.get("config_id") != expected["config_id"]:
                raise ValueError(f"configuration mismatch for {case['id']} / {expected['method']}")
            if not str(record["config_id"]).startswith(expected["model"] + "__"):
                raise ValueError(f"model mismatch for {case['id']} / {expected['method']}")
            if instruction_source := expected.get("instruction_source"):
                instruction = (ROOT / instruction_source).read_text().rstrip("\n")
                digest = hashlib.sha256(instruction.encode()).hexdigest()[:8]
                if not str(record["config_id"]).endswith(f"__ip{digest}"):
                    raise ValueError(
                        f"instruction hash mismatch for {case['id']} / {expected['method']}"
                    )
            observed = f"{int(record.get('n_passed', 0))}/{int(record.get('n_total', 1))}"
            if observed != expected["passed"]:
                raise ValueError(f"outcome mismatch for {case['id']} / {expected['method']}")
            if "workload_tokens" in expected and record.get("tokens") != expected["workload_tokens"]:
                raise ValueError(f"workload-token mismatch for {case['id']} / {expected['method']}")
            if case["benchmark"].startswith("SWE-bench"):
                patch = (record.get("trace") or {}).get("generated_code")
                if not str(patch or "").strip():
                    raise ValueError(f"missing patch for {case['id']} / {expected['method']}")
            checked += 1
    return len(spec["cases"]), checked


def main() -> None:
    cases, rows = validate()
    print(f"verified {rows} deployed configurations across {cases} supplementary cases")


if __name__ == "__main__":
    main()
