"""Read reported control outcomes and recompute the raw-token router cost."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

from src.config import MODEL_REGISTRY

DATA = Path(__file__).resolve().parents[1] / "data"


def read_rows(name):
    with (DATA / "search_controls" / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def analyze():
    controls = read_rows("reported_controls.csv")
    validation = json.loads((DATA / "search_controls/reported_validation.json").read_text())
    route = json.loads((DATA / "raw_results/lcb_primary_raw_budget_routellm.json").read_text())
    costs, tokens = [], Counter()
    for row in read_rows("router_search.csv"):
        model = row["model"]
        rates = MODEL_REGISTRY[model]
        inputs, outputs = int(row["input_tokens"]), int(row["output_tokens"])
        tokens[model] += inputs + outputs
        costs.append((inputs * rates.api_input_price_per_1m + outputs * rates.api_output_price_per_1m) / 1e6)
    if sum(tokens.values()) != route["offline_tokens"] or not math.isclose(sum(costs), route["offline_cost_usd"], abs_tol=1e-8):
        raise ValueError("Raw router search ledger differs from its reported budget or cost")
    return dict(controls=controls, validation=validation,
                router_search_tokens=dict(tokens), router_search_usd=sum(costs))


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
