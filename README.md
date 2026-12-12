# COMPAS

**COMPAS** (**C**ode-generation **O**ptimization over **M**odels, **P**rompts, **A**nd Decoding **S**ettings) optimizes the quality-cost trade-off in code generation under a fixed search budget. To account for differences in task difficulty, COMPAS first selects a model for each task group and then tunes its prompt and decoding settings to balance quality and cost. At test time, it routes each task to a configuration learned for its group. For details, see our [AAAI-27 paper on arXiv](https://arxiv.org/abs/2608.04336).

## Quick Start (offline, no API cost)

From the repository root, verify the archived results, prompts, cases, statistical ranks,
and the files in this release. Once installed, the verifier runs offline and leaves the archived results unchanged. Allow about 10–20 minutes for first-time environment setup,
less than one minute for verification, and roughly 2 GB for the Conda
environment. Network access is needed only while creating the environment and
installing the R package.

```bash
conda env create -f scripts/environment-stats.yml
conda activate compas-artifact-stats
export PATH="$CONDA_PREFIX/bin:$PATH"
Rscript -e "install.packages('ScottKnottESD', repos='https://cloud.r-project.org', dependencies=FALSE)"
Rscript -e "stopifnot(as.character(packageVersion('ScottKnottESD')) == '2.0.3')"
python -m scripts.verify_artifact
```

The verifier should finish with the following line.

```text
verified 12 comparisons, 64 raw result files, and 231 release files
```

For a closer look at individual results, follow **Reproduce without API** below. To collect new results, use **Reproduce with API**, where model calls incur charges.

## Project Structure

| Root entry | Purpose |
|---|---|
| [data/](data/README.md) | Task outcomes, reported controls, prompts, examples, derived statistics, and checksums. |
| [scripts/](scripts/) | Experiment runners, analysis commands, the [offline environment](scripts/environment-stats.yml), and [model evaluation dependencies](scripts/requirements.txt). |
| [src/](src/) | COMPAS, shared evaluation code, model configuration, and baseline implementations. |
| [tests/](tests/) | Offline smoke tests and unit tests. |
| [LICENSE](LICENSE) | MIT license for COMPAS. |
| [README.md](README.md) | Setup, verification, and experiment commands. |

To follow the two search stages, start with [compas_offline_runner.py](src/compas_offline_runner.py), which selects a model for each group.
Then [compas_phase2.py](src/compas_phase2.py) uses [GEPA](src/third_party/gepa/) to tune the prompt and decoding settings together.
For the baseline comparison, [PromiseTune](src/third_party/promisetune/) provides the upstream tuner.

## Reproduce without API (no cost, no API key)

**Setup**

After completing the quick start, keep the same Conda environment active for the commands below.
To check that Python can load the R package used for ranking, run

```bash
python -c "from rpy2.robjects.packages import importr; importr('ScottKnottESD'); print('OK')"
```

**Effectiveness and robustness on LiveCodeBench (Tables 3 and 4)**

For the main comparison, use `lcb_primary_raw_budget`. On the 175 test problems, COMPAS reaches 52.8% Pass@1 at a total cost of $4.92, compared with 45.9% at $36.57 for EcoTune.

To inspect the configurations used at test time, see [final settings](data/final_settings.csv). Each row gives the method, model, prompt and strategy IDs, decoding settings, and task count for one configuration. For the associated tasks, match the configuration ID against the results in the manifest. To regenerate the list, run `python -m scripts.list_settings`. To check which values occurred in the non-test records for Figure 2, run `python -m scripts.list_settings --observed`.

For the five-seed comparison, use the five `lcb_v6_seed*` entries. As described in Appendix C, RouteLLM uses a raw-token budget in the main comparison and a price-adjusted budget across the five seeds.

```bash
# Table 3, left. Main comparison and paired tests.
python -m scripts.recompute_statistics --experiment lcb_primary_raw_budget

# Table 3, middle. Random split.
python -m scripts.recompute_statistics --experiment lcb_random_split_seed42

# Table 3, right. Five search seeds.
for seed in 42 7 123 2024 31337; do
    python -m scripts.recompute_statistics --experiment "lcb_v6_seed${seed}"
done

# Table 4. Group means and Scott–Knott ESD ranks.
python -m scripts.compute_group_breakdown --experiment lcb_v6_seed42
```

**Generalization (Table 5)**

To check the repository-level results, compare the number of resolved tasks on SWE-bench Verified-mini.
Then use the Devstral and Qwen3.5 runs to check generalization across model families.

```bash
# COMPAS resolves 38 of 50 tasks.
python -m scripts.recompute_statistics --experiment swebench_verified_mini_seed123

# COMPAS reaches 27.1% on Devstral and 40.6% on Qwen3.5.
python -m scripts.recompute_statistics --experiment lcb_devstral_seed42
python -m scripts.recompute_statistics --experiment lcb_qwen_seed42
```

**Component ablation (Table 6 and Appendix A)**

For Table 6, run `python -m scripts.generate_paper_table_stats` and inspect `ablation_seed42` in `data/paper_table_stats.json`. The script recomputes full COMPAS and the six original variants from task records. For `No-Model-Probe`, it imports the reported Pass@1, 95% confidence interval, cost, and time from the `joint_no_probe_1m` row of `data/search_controls/reported_controls.csv`.

For the prompt-only and decoding-only reruns in Appendix A, inspect `prompt_only_1m` and `config_only_1m` in the same CSV.
These rerun `No-Decoding-Search` and `No-Prompt-Search`, respectively.
To match each reported score to the models and decoding settings in Appendix A, Table 4, join [control settings](data/search_controls/final_settings.csv) to [control scores](data/search_controls/reported_controls.csv) on `control`. Each score covers the entire control, including all its settings.

```bash
python -m scripts.recompute_statistics --experiment lcb_component_ablation_seed42
python -m scripts.compute_group_breakdown --experiment lcb_component_ablation_seed42
python -m scripts.analyze_search_controls
```

**Sensitivity analysis (Table 7)**

To compare grouping, routing, budget, reflection, and front selection, run the sensitivity analysis.
Then check the predicted difficulty labels against the released labels.

```bash
python -m scripts.recompute_statistics --experiment lcb_sensitivity_seed42
python -m scripts.verify_router_analysis
```

**Raw token accounting (offline, online, input, and output)**

To separate search from test costs, inspect the token counts for the main comparison or all archived experiments.
For comparisons at ten outputs per task, the analysis charges ten times the cost of the single temperature-zero output. For details on token accounting, see the [data guide](data/README.md).

```bash
python -m scripts.compute_token_accounting --experiment lcb_primary_raw_budget
python -m scripts.compute_token_accounting --all
```

**Supplementary evidence for Figure 2 and the prompt library**

Figure 2 uses 880 release-v5 problems. To check that these exclude all 175 v6-only test tasks, verify the exploratory records before generating the three plots.
Then check the prompt assignments and examples against the recorded results.

```bash
python -m scripts.generate_exploratory_observations_figure --verify
python -m scripts.generate_exploratory_observations_figure --output-dir ../compas-figures --metrics ../compas-figure-metrics.json
python -m scripts.verify_prompt_materials
python -m scripts.verify_case_studies
```

**Whole-artifact checks**

To check all 12 comparisons together, run the following commands.
The second command regenerates `data/paper_table_stats.json` and `data/statistical_ranks.csv`, so use a clean copy when rebuilding those files.

```bash
python -m scripts.recompute_statistics --all
python -m scripts.generate_paper_table_stats
python -m scripts.verify_artifact
```

## Reproduce with API (real cost, real API key)

To run new evaluations, create a separate Python environment in the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/requirements.txt
```

Before paying for model calls, run the synthetic pipeline and unit tests.

```bash
python -m pytest -c tests/pytest.ini tests/smoke/test_compas_full_pipeline.py tests/smoke/test_lcb_eval_harness.py
python -m pytest -c tests/pytest.ini tests/unit/
```

For the main experiment, set `DEEPSEEK_API_KEY` in your environment using a key from [DeepSeek](https://platform.deepseek.com).
For other providers, check `MODEL_REGISTRY` in [src/config.py](src/config.py).
To resume a run, keep its output directory and evaluation cache together. A cache miss can trigger a paid call, so use the offline commands above to inspect published results.

Allow about 5.5 GB for LiveCodeBench and additional disk space for each SWE-bench task image.
To check the API setup before a full run, evaluate one problem and inspect `pass_at_1` in `results/setup_check/default_config_results.json`.

```bash
python -m scripts.run_lcb_default \
    --model-id deepseek-v4-flash --sampling-id default_decoding \
    --test-version v6 --n-test 1 --n-samples-online 1 \
    --output-dir results/setup_check
```

### Effectiveness and Robustness on LiveCodeBench (175 problems)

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
    --phase2-reflect-max-failures 10 --phase2-reflect-max-successes 10 \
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

For the random split, replace the split and size flags with `--train-version random30 --test-version random30 --n-train 90 --n-test 90` and use fresh output and cache paths.
For component ablations and sensitivity studies, run `python -m scripts.run_lcb_ablation --help` to inspect the available settings.
For example, to search jointly over models, prompts, and decoding settings, run

```bash
python -m scripts.run_lcb_ablation \
    --model-id deepseek-v4-flash --model-pool deepseek-v4-flash,deepseek-v4-pro \
    --train-version release_v5 --test-version v6 --problem-type all \
    --n-train 880 --n-test 175 --max-tokens 1000000 --seed 42 \
    --n-samples 1 --n-samples-online 10 --joint-model-search --raw-token-budget \
    --dataset-path results/lcb_joint/eval_dataset.jsonl --output-dir results/lcb_joint
```

After the search, recompute the Table 6 metrics from the task outcomes and the Appendix E.2 validation counts from the round traces.

```bash
python -m scripts.summarize_lcb_run results/lcb_joint/lcb_results.json --traces results/lcb_joint
```

For a combined validation count, supply one directory per search after `--traces`. To compute only the task metrics, omit that option.

### Generalization: SWE-bench Verified-mini (50 held-out tasks)

The study uses the 44 training IDs and 50 test IDs included in `data/`.
For these runs, `mini-swe-agent` uses an OpenAI-compatible provider interface and the official task images require a container runtime.
If you use Singularity or Apptainer, the following optional settings let repeated evaluations reuse converted images.

```bash
export MSWEA_SINGULARITY_EXECUTABLE="$PWD/scripts/singularity_locked.sh"
export COMPAS_SINGULARITY_SIF_CACHE_DIR="$PWD/cache/singularity_sif"
export COMPAS_SINGULARITY_LOCK_DIR="$PWD/cache/singularity_locks"
```

Next, set the provider credentials and run each method from the repository root.
For COMPAS, first run Default on the training pool to identify the tasks used for tuning.

```bash
export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export OPENAI_BASE_URL=https://api.deepseek.com

# Default
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --default-sampling-id t1.0_p1.0_f0.0 \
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
    --default-sampling-id t1.0_p1.0_f0.0 \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 0 --n-test 44 \
    --test-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run default \
    --output-dir results/swebench_default_on_train

python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --default-sampling-id t1.0_p1.0_f0.0 \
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
    --model-id deepseek-v4-pro --model-pool deepseek-v4-flash,deepseek-v4-pro \
    --default-sampling-id t1.0_p1.0_f0.0 \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run routellm \
    --output-dir results/swebench_routellm

# EcoTune
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --default-sampling-id t1.0_p1.0_f0.0 \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run ecotune \
    --output-dir results/swebench_ecotune

# PromiseTune
python -m scripts.run_agent_compas --agent-backend mini-swe-agent \
    --model-id deepseek-v4-pro --model-pool deepseek-v4-pro \
    --default-sampling-id t1.0_p1.0_f0.0 \
    --swebench-dataset princeton-nlp/SWE-bench_Verified --swebench-split test \
    --swebench-sample-mode random --seed 123 --n-train 44 --n-test 50 \
    --train-ids-file data/swebench_split/train_ids_seed123_outside_verified_mini.txt \
    --test-ids-file data/verified_mini_split/test_ids.txt \
    --max-tokens 4000000 --n-samples 1 --n-samples-online 1 --run promisetune \
    --output-dir results/swebench_promisetune
```

## License

COMPAS uses the [MIT license](LICENSE).
The bundled GEPA and PromiseTune components retain their respective MIT and Apache 2.0 licenses. See the [third-party notices](src/third_party/THIRD_PARTY_LICENSES.md) for attribution and the [GEPA patch notes](src/third_party/gepa/PATCHES.md) for local changes.
