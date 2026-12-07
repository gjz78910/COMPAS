# Local patches to vendored GEPA

This directory vendors [GEPA](https://github.com/gepa-ai/gepa) (Agrawal et
al., 2025, arXiv:2507.19457), pinned at upstream commit
`159d71f85082bdc6b3d9e74f3e6a0a59afa87854` (2026-03-23), MIT licensed — see
`LICENSE` in this directory. COMPAS's phase-2 search (`src/compas_phase2.py`)
calls this library directly (`gepa.api.optimize`) as its optimization engine;
it is not reimplemented.

Three files carry small local patches on top of that pinned commit. This
file documents exactly what changed and why, so the delta from upstream is
fully disclosed.

## `src/gepa/core/engine.py` — cost-aware acceptance tie-break

Upstream accepts a new candidate only on strict subsample-score improvement
(`new_sum > old_sum`). The patch adds a tie-break: when the new candidate's
subsample score is *equal* to the parent's (within `1e-12`), it is still
accepted if its token cost (`subsample_cost_after_sum`, read from the
candidate's `neg_tokens` objective) is lower than the parent's. This lets the
search accept a cheaper candidate that performs identically, rather than
only ever accepting on a strict quality gain — directly supporting COMPAS's
quality/token-cost tracking (main.tex's "records raw input tokens, raw
output tokens, and provider cost").

Log messages and the rejection-notification `reason` string are updated to
report which path (`score_gain` vs `score_tie_lower_cost`) fired.

## `src/gepa/proposer/reflective_mutation/reflective_mutation.py` — cost summing + no-op guard

Two changes:

1. Adds `_sum_cost_from_objective_scores()`, which sums the `neg_tokens`
   field across a batch's objective-score dicts. This is the cost figure the
   `engine.py` tie-break (above) reads via a new `metadata` dict
   (`subsample_cost_before_sum` / `subsample_cost_after_sum`) attached to
   `CandidateProposal`. Upstream's `CandidateProposal` carried no cost
   metadata at all.
2. Adds a no-op guard: if the reflection model's proposed edit produces a
   candidate identical to its parent (`new_candidate == curr_prog`), the
   proposer now logs and returns `None` immediately instead of paying for a
   full evaluation of a candidate that cannot change anything.

## `src/gepa/visualization.py` — minor type-safety fix

Coerces candidate component values to `str` before writing them into the
DOT/HTML tree exports (`str(comp_text)`, `{k: str(v) for k, v in ...}`).
Upstream assumed all candidate values were already strings; COMPAS's joint
candidates carry non-string sampling fields (temperature, top_p, etc.), which
crashed the visualizer without this fix. No effect on search behavior.

## Everything else

No search/reflection core, adapter protocol, or API file is otherwise modified.
The adapter README only labels links to intentionally omitted optional adapters
so artifact browsing does not lead reviewers to missing directories.

## Trimmed from the upstream tree (not a code patch — files removed, not edited)

Upstream GEPA ships several optional integrations for other users of the
library (DSPy programs, MCP servers, terminal-bench, RAG, anymath
benchmarks) plus its own `gskill/` SWE-bench harness and full test suite.
COMPAS only ever imports `gepa.core.adapter` and `gepa.api` (which in turn
need `gepa.adapters.default_adapter`, `gepa.adapters.optimize_anything_adapter`,
and `gepa.examples.aime` — all still present, confirmed by import trace).
The rest is not part of COMPAS's dependency graph and is excluded from this
vendored copy to avoid pulling in optional dependencies COMPAS never uses
(`docker`, `dspy`, `mcp`, `terminal_bench`, `swesmith`, `pydantic`, `yaml`,
`python-dotenv`): `gskill/`, `adapters/{dspy_adapter,dspy_full_program_adapter,
generic_rag_adapter,mcp_adapter,terminal_bench_adapter,anymaths_adapter}/`,
`examples/{anymaths-bench,dspy_full_program_evolution,mcp_adapter,rag_adapter,
terminal-bench}/`, upstream's own `tests/`, `docs/`, `examples/` (top-level,
not `gepa/examples/`), `assets/`, and `.git/`. Nothing on COMPAS's actual
import path was removed — verified by `import gepa; from gepa.core.adapter
import EvaluationBatch; from gepa.api import optimize` succeeding against
this trimmed copy.
