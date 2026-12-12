# Third-party licenses

This artifact's own code (`src/`, `scripts/`, `tests/`) is MIT licensed —
see `LICENSE`. It vendors two external projects under `src/third_party/`,
each keeping its own name and license, unmodified in naming per the
respective project's terms.

## `src/third_party/gepa/` — GEPA

- **Source**: https://github.com/gepa-ai/gepa, pinned at commit
  `159d71f85082bdc6b3d9e74f3e6a0a59afa87854` (2026-03-23).
- **License**: MIT, Copyright © 2025 Lakshya A. Agrawal — full text in
  `src/third_party/gepa/LICENSE`, unmodified and shipped alongside the code
  as required by the license's "include the above copyright notice" term.
- **Citation**: Agrawal et al., "GEPA: Reflective Prompt Evolution Can
  Outperform Reinforcement Learning," arXiv:2507.19457, 2025.
- **Usage**: COMPAS's phase-2 search (`src/compas_phase2.py`) calls this
  library directly (`gepa.api.optimize`) as its reflective-mutation engine.
- **Local patches**: three small behavioral/type-safety patches are applied
  on top of the pinned commit — see `src/third_party/gepa/PATCHES.md` for
  the exact, fully-disclosed diff and rationale for each.

## `src/third_party/promisetune/` — PromiseTune

- **Source**: https://github.com/ideas-labo/PromiseTune (Chen & Chen,
  ICSE'26).
- **License**: Apache License 2.0 — full text in
  `src/third_party/promisetune/LICENSE`.
- **Usage**: used unmodified as one of the paper's baseline methods
  (`scripts/baselines_promisetune.py` bridges our LLM config space and live
  evaluator into the official implementation's expected data interface via
  monkeypatching `read_file.get_data`; the causal-discovery/purification
  algorithm itself runs verbatim). Requires extra dependencies not needed by
  the rest of the artifact: `pip install lingam causal-learn`.

## Datasets (not vendored, downloaded at runtime)

- **LiveCodeBench** (Jain et al., ICLR 2025) — downloaded via
  `huggingface_hub.hf_hub_download("livecodebench/code_generation_lite", ...)`
  in `src/data.py`. Public, no local copy shipped.
- **SWE-bench Verified-mini** — a stratified subset of SWE-bench Verified,
  evaluated via the official SWE-bench Docker images. Public, no local copy
  shipped.
