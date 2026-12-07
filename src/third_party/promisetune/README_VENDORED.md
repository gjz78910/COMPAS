# Vendored PromiseTune (official)

Unmodified copy of the official implementation from
https://github.com/ideas-labo/PromiseTune (Chen & Chen, ICSE'26).

Only the data source is swapped at runtime by
`scripts/baselines_promisetune.py`, which monkeypatches
`read_file.get_data` to feed the live LLM evaluator instead of a static CSV.

Requires extra deps: pip install lingam causallearn doepy
