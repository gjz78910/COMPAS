# Data guide

The manifest in `raw_results/manifest.json` maps each comparison to its result files. Each LiveCodeBench test record identifies the task, the deployed configuration, and the number of passing and sampled outputs. Analysis pairs methods by task ID. The SWE-bench records instead report one resolution outcome per repository task.

| Directory or file | Contents |
|---|---|
| `raw_results/` | Per-task outcomes, reported configurations, search counters, and timings for the main comparisons and original ablations. |
| `exploratory_records/` | Training records for the three comparisons in Figure 2 and their plotted values. |
| `search_controls/` | The reported control scores, validation summary, and a model-level input/output ledger for the raw-budget router. |
| `router_analysis/` | Released and predicted difficulty labels and interface assignments for the 175 test tasks. |
| `prompt_materials/` and `prompts/` | Selected configurations, front entries, and prompts used in the supplementary case studies. |
| `swebench_split/` and `verified_mini_split/` | IDs used for repository-level training and testing. |
| `paper_table_stats.json` and `statistical_ranks.csv` | Regenerated table cells and ranks. |
| `reported_pairwise_stats.json` and `case_studies.json` | Paired test results and the mapping from illustrative cases to task records. |

## Search and deployment costs

For newer LiveCodeBench records, the analysis prices the input and output counts of the serving model separately. For records that retain only a standardized token total, it uses the documented base model and its measured input-token fraction. The script stores these fractions alongside the cost calculation. On the ten-output workload, deterministic outputs incur ten charges. Time uses the recorded search and generation time, counting the deterministic call once. For SWE-bench, the analysis reads actual input and output counts from the task trace and reports deployment cost where search cost was unavailable.

## Search controls

`reported_controls.csv` lists the Pass@1 values for the supplementary controls, and `reported_validation.json` summarizes the validation decisions. For Table 6, the `joint_no_probe_1m` row also gives the Pass@1 interval bounds in percent, total cost in US dollars, and runtime in hours. The router's training token counts in `router_search.csv` reproduce its search cost at the study's model prices. [Reproduction commands](../README.md)
