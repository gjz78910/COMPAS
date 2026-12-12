"""List final configurations and observed Figure 2 domains from public records."""
import csv
import json
import sys
from collections import Counter

from scripts.generate_paper_table_stats import DEFAULT_MANIFEST, _node


def configurations():
    manifest = json.loads(DEFAULT_MANIFEST.read_text())
    for experiment, spec in manifest.items():
        if experiment.startswith("_"):
            continue
        for method, entry in spec["methods"].items():
            node = _node(entry["path"], entry.get("key"))
            counts = Counter(row.get("effective_config_id") or row.get("config_id")
                             or node.get("config_id") for row in node["test_results"])
            for identifier, count in sorted(counts.items()):
                model, prompt, strategy, preset, *_ = identifier.split("__")
                if preset in ("low_temperature_decoding", "H1"):
                    temp, top_p, penalty = "0.0", "0.75", "0.0"
                else:
                    t, p, f = preset.split("_")
                    if not (t.startswith("t") and p.startswith("p") and f.startswith("f")):
                        raise ValueError("Unknown sampling preset")
                    temp, top_p, penalty = t[1:], p[1:], f[1:]
                yield (experiment, method, model, prompt, strategy, temp, top_p,
                       penalty, count, identifier)


def observed():
    fields = ("model_id", "template_id", "strategy_id", "temperature", "top_p", "frequency_penalty")
    values = {field: set() for field in fields}
    path = DEFAULT_MANIFEST.parents[1] / "exploratory_records/deepseek_non_test_records.jsonl"
    with path.open() as records:
        for line in records:
            row = json.loads(line)
            for field in fields:
                values[field].add(row[field])
    return {field: dict(count=len(items), values=sorted(items)) for field, items in values.items()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", action="store_true", help="List non-test exploratory values")
    if parser.parse_args().observed:
        print(json.dumps(observed(), indent=2))
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("experiment", "method", "model", "template", "strategy",
                         "temperature", "top_p", "frequency_penalty", "tasks", "config_id"))
        writer.writerows(configurations())
