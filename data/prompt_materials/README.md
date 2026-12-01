# Prompt materials

`lcb_v6_seed42/` is the exact final prompt library, configuration registry, and
per-group Pareto fronts for the primary LiveCodeBench seed-42 result. The
registry identifies the four invocation configurations used in the 175 online
test outcomes in `../raw_results/lcb_v6_seed42_compas.json`.

Stage 2 begins with the following instruction.

> You will be given a problem specification and will generate a correct Python solution that matches the specification and passes all tests.

The reflection instruction is implemented verbatim as
`src/compas_phase2.py::_REFLECT_JOINT_SYSTEM`; it permits edits only to the
instruction and decoding settings, uses the supplied failures, history, Pareto,
and trajectory evidence, and requires one JSON object as output.

Run the following command to check the files against the primary result.

```bash
python -m scripts.verify_prompt_materials
```
