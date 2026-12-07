"""Helpers for logging compile-failed generated samples."""

import ast
import json
import os
from datetime import datetime
from typing import Optional


def _syntax_error_details(code: str) -> Optional[dict]:
    """Return SyntaxError details if code fails to parse, else None."""
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return {
            "msg": exc.msg,
            "lineno": exc.lineno,
            "offset": exc.offset,
            "text": (exc.text or "").strip() or None,
        }


def append_compile_failure(
    log_path: str,
    *,
    problem_id: str,
    config_id: str,
    model_id: str,
    dataset: str,
    split: str,
    sample_index: int,
    extracted_code: str,
    combined_code: str,
    error_message: Optional[str] = None,
) -> None:
    """Append one compile-failure record to JSONL."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(),
        "problem_id": problem_id,
        "config_id": config_id,
        "model_id": model_id,
        "dataset": dataset,
        "split": split,
        "sample_index": sample_index,
        "extracted_code": extracted_code,
        "combined_code": combined_code,
    }
    if error_message:
        record["error_message"] = error_message

    syntax_error = _syntax_error_details(combined_code)
    if syntax_error is not None:
        record["syntax_error"] = syntax_error

    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")
