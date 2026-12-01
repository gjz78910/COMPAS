"""Verify the exact seed-42 prompt materials used by the primary result.

Usage:
    python -m scripts.verify_prompt_materials
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "data/prompt_materials/lcb_v6_seed42"
CHECKSUMS = ROOT / "data/prompt_materials/SHA256SUMS"


def _expected_checksums(path: Path = CHECKSUMS) -> dict[str, str]:
    expected = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        expected[Path(relative.lstrip("*")).name] = digest
    required = {"prompt_library.json", "config_registry.json", "pareto_fronts.json"}
    if set(expected) != required:
        raise ValueError(f"prompt checksum coverage differs: {sorted(expected)}")
    return expected


def validate(materials: Path = MATERIALS) -> tuple[int, int]:
    """Check files, prompt hashes, front references, and deployed configurations."""
    for name, expected in _expected_checksums().items():
        actual = hashlib.sha256((materials / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch: {name}")

    library = json.loads((materials / "prompt_library.json").read_text())
    registry = json.loads((materials / "config_registry.json").read_text())
    fronts = json.loads((materials / "pareto_fronts.json").read_text())
    if set(library) != {"1ff28bfe", "5a1a5f4a", "ee463e08", "f61a5f57"}:
        raise ValueError("unexpected prompt-library entries")
    for config_id, record in registry.items():
        prompt_key = hashlib.sha256(record["instruction_prefix"].encode()).hexdigest()[:8]
        if prompt_key not in library or library[prompt_key] != record["instruction_prefix"]:
            raise ValueError(f"registry prompt mismatch: {config_id}")
    front_ids = {
        entry["config_id"] for entries in fronts.values() for entry in entries
    }
    if not front_ids <= set(registry):
        raise ValueError("Pareto front refers to an unknown configuration")

    result = json.loads((ROOT / "data/raw_results/lcb_v6_seed42_compas.json").read_text())
    deployed_ids = {
        row["effective_config_id"]
        for row in result["compas"]["test_results"]
    }
    if not deployed_ids <= set(registry):
        raise ValueError("primary-result configuration is missing from the registry")
    return len(library), len(deployed_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", type=Path, default=MATERIALS)
    args = parser.parse_args()
    prompts, deployed = validate(args.materials)
    print(f"verified {prompts} prompt instructions and {deployed} deployed configurations")


if __name__ == "__main__":
    main()
