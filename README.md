# COMPAS

COMPAS learns how to configure code generation under a search budget. It first probes a model pool for each task group, then tunes the selected model's prompt and decoding settings together. At deployment it reuses a configuration learned for the new task's group. This repository accompanies *COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation* (AAAI-27).

## Recompute the published results

Run the following commands from the repository root. The analysis uses the archived task outcomes. It requires network access during installation and runs offline thereafter.

```bash
conda env create -f environment-stats.yml
conda activate compas-artifact-stats
export PATH="$CONDA_PREFIX/bin:$PATH"
Rscript -e "install.packages('ScottKnottESD', repos='https://cloud.r-project.org', dependencies=FALSE)"
Rscript -e "stopifnot(as.character(packageVersion('ScottKnottESD')) == '2.0.3')"
python -m scripts.verify_artifact
```

The verifier checks the task IDs and sample counts, rebuilds the published statistics, and validates the release checksums. To inspect a particular result, run the corresponding command below.

| Result in the paper | Command |
|---|---|
| Figure 2 and the three exploratory comparisons | `python -m scripts.generate_exploratory_observations_figure --verify` |
| Figure 2 as three vector PDFs | `python -m scripts.generate_exploratory_observations_figure --output-dir ../compas-figures --metrics ../compas-figure-metrics.json` |
| Main LiveCodeBench comparison and paired tests | `python -m scripts.recompute_statistics --experiment lcb_primary_raw_budget` |
| All seeds, the random split, SWE-bench, model families, ablations, and sensitivities | `python -m scripts.recompute_statistics --all` |
| Main tables, resource estimates, bootstrap intervals, and five-seed ranks | `python -m scripts.generate_paper_table_stats` |
| Six-group breakdown across five seeds | `python -m scripts.compute_group_breakdown --all` |
| Matched search controls, fixed-model comparisons, validation rounds, and router budget | `python -m scripts.analyze_search_controls` |
| Predicted difficulty, prompt assignments, and task-level cases | `python -m scripts.verify_router_analysis`, `python -m scripts.verify_prompt_materials`, `python -m scripts.verify_case_studies` |

The primary comparison uses 175 release-v6 tasks and a workload of ten outputs per task. Each task contributes equally to Pass@1. At temperature zero, the one deterministic output represents ten completions and its cost is charged ten times. The raw-budget router reaches 41.7% at $4.90 for search and deployment together. COMPAS reaches 52.8% at $4.92 and EcoTune reaches 45.9% at $36.57. The five-seed series keeps the original router counter at all five seeds, including seed 42. Its per-seed results can be inspected with `--experiment lcb_v6_seed42` and the other seed identifiers in the manifest.

## Run new model evaluations

The commands below require provider access and incur usage charges. Search and generation can vary across runs even with the same seed. Use Python 3.10, install `requirements.txt`, and set `DEEPSEEK_API_KEY` in the environment. Keep each run's outputs and evaluation cache together so interrupted runs resume the same configuration. For the offline statistics, use the pinned analysis environment above.

### LiveCodeBench

The main experiment trains on 880 release-v5 tasks and tests on 175 new release-v6 tasks. The following commands use the study's five methods.

```bash
# Default
python -m scripts.run_lcb_default \
    --model-id deepseek-v4-pro --sampling-id default_decoding \
    --test-version v6 --problem-type all --n-test 175 --n-samples-online 10 --seed 42 \
    --output-dir results/lcb_default

# COMPAS
python -m scripts.run_lcb_experiments \
    --model-id deepseek-v4-flash --small-model-id deepseek-v4-flash --large-model-id deepseek-v4-pro --model-pool deepseek-v4-flash,deepseek-v4-pro \
    --train-version release_v5 --test-version v6 --problem-type all \
    --n-train 880 --n-test 175 --max-tokens 1000000 --seed 42 \
    --n-samples 1 --n-samples-online 10 --model-probe-budget-ratio 0.1 \
    --phase2-reflect-max-failures 5 --phase2-reflect-max-successes 5 \
    --skip-promisetune --skip-ecotune --skip-routellm \
    --output-dir results/lcb_compas

# RouteLLM
python -m scripts.run_lcb_experiments \
    --model-id deepseek-v4-flash --small-model-id deepseek-v4-flash --large-model-id deepseek-v4-pro --model-pool deepseek-v4-flash,deepseek-v4-pro \
    --train-version release_v5 --test-version v6 --problem-type all \
    --n-train 880 --n-test 175 --max-tokens 1000000 --seed 42 \
    --n-samples 1 --n-samples-online 10 \
    --skip-promisetune --skip-ecotune --skip-compas \
    --router-raw-budget --dataset-path results/lcb_routellm/eval_dataset.jsonl \
    --output-dir results/lcb_routellm

# EcoTune
python -m scripts.run_lcb_experiments \
    --model-id deepseek-v4-flash --small-model-id deepseek-v4-flash --large-model-id deepseek-v4-pro --model-pool deepseek-v4-flash,deepseek-v4-pro \
    --train-version release_v5 --test-version v6 --problem-type all \
    --n-train 880 --n-test 175 --max-tokens 1000000 --seed 42 \
    --n-samples 1 --n-samples-online 10 \
    --skip-promisetune --skip-routellm --skip-compas \
    --output-dir results/lcb_ecotune

# PromiseTune
python -m scripts.run_lcb_experiments \
    --model-id deepseek-v4-flash --small-model-id deepseek-v4-flash --large-model-id deepseek-v4-pro --model-pool deepseek-v4-flash,deepseek-v4-pro \
    --train-version release_v5 --test-version v6 --problem-type all \
    --n-train 880 --n-test 175 --max-tokens 1000000 --seed 42 \
    --n-samples 1 --n-samples-online 10 \
    --skip-ecotune --skip-routellm --skip-compas \
    --output-dir results/lcb_promisetune
```

For the additional controls, each independent execution starts with the supplied training history, which contains 60 aggregate records across the six difficulty and interface groups. The function below reproduces the common search settings. Give each execution a separate output directory. The final arguments specify the control.

```bash
run_control () {
    local output="$1" budget="$2"
    shift 2
    mkdir -p "$output"
    python -m scripts.run_lcb_ablation \
        --model-id deepseek-v4-flash --model-pool deepseek-v4-flash,deepseek-v4-pro \
        --train-version release_v5 --test-version v6 --problem-type all \
        --n-train 880 --n-test 175 --seed 42 --n-samples 1 --n-samples-online 10 \
        --raw-token-budget --max-tokens "$budget" --model-probe-budget-ratio 0.10 \
        --phase2-reflect-max-failures 5 --phase2-reflect-max-successes 5 \
        --fixed-history-pack --phase2-history-pack-path data/search_controls/initial_history.json \
        --dataset-path "$output/eval_dataset.jsonl" --output-dir "$output" "$@"
}
run_control ../compas-runs/joint-1 1000000
run_control ../compas-runs/prompt-1 1000000 --phase2-ablate no-sampling-opt
run_control ../compas-runs/decoding-1 1000000 --phase2-ablate no-prompt-opt
run_control ../compas-runs/joint-model-1 1000000 --joint-model-search
run_control ../compas-runs/joint-2m-1 2000000
```

The grouping control uses `--phase2-ablate no-difficulty-grouping` to pool tasks by interface. A fixed generation model uses a one-model `--model-pool`. The archived scores for these separate searches and their realized token counts are in the supplementary control table.

### SWE-bench Verified-mini

The study uses the 44 training IDs and 50 test IDs included in `data/`. The agent uses the OpenAI-compatible provider interface. Export its key and base URL before running the commands. The official task images require a container runtime and disk space for the images.

```bash
export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export OPENAI_BASE_URL=https://api.deepseek.com

# Default
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run default \
    --output-dir results/swebench_default

# COMPAS
# `--compas-train-filter default_failed_noninfra` needs a prior Default
# result for every training task (it searches only on tasks Default
# actually failed). Produce that first by running Default *on the train
# pool itself* (pass the train IDs as --test-ids-file for this one-off
# step) and reuse its saved progress file below.
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 0 --n-test 44 \
    --test-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run default \
    --output-dir results/swebench_default_on_train

python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --compas-grouping difficulty --compas-train-filter default_failed_noninfra \
    --compas-train-default-jsonl results/swebench_default_on_train/default_replay_progress.jsonl \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --model-probe-budget-ratio 0.1 --run compas \
    --output-dir results/swebench_compas

# RouteLLM
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run routellm \
    --output-dir results/swebench_routellm

# EcoTune
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run ecotune \
    --output-dir results/swebench_ecotune

# PromiseTune
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run promisetune \
    --output-dir results/swebench_promisetune
```

The data guide describes the archived inputs and cost conventions. COMPAS is released under the MIT license. The bundled GEPA and PromiseTune components retain their upstream licenses. [Data guide](data/README.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES.md)
