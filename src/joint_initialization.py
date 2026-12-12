"""Evaluate complete initial candidates before allocating joint-search rounds."""
import json
import random
from dataclasses import asdict
from pathlib import Path
from src.config import PipelineConfig, SamplingParams
from src.compas_phase2 import _seed_candidate


# Table 6, No-Model-Probe. Seed each group with a complete candidate and charge its evaluation.
def initialize_groups(groups, model_pool, seed, evaluate, output_dir, budget):
    path = Path(output_dir) / 'joint_initialization.json'
    assignments = list(model_pool) * ((len(groups) + len(model_pool) - 1) // len(model_pool))
    assignments = assignments[:len(groups)]
    random.Random(seed).shuffle(assignments)
    expected = {gid: {'model_id': mid, 'problem_id': sorted(problems, key=lambda p: p.problem_id)[0].problem_id}
                for (gid, problems), mid in zip(sorted(groups.items()), assignments)}
    state = json.loads(path.read_text()) if path.exists() else {'seed': seed, 'expected': expected, 'groups': {}}
    if state['seed'] != seed or state['expected'] != expected:
        raise ValueError('Checkpoint uses different group assignments or seed')
    spent = sum(row['tokens'] for row in state['groups'].values())
    for gid, item in expected.items():
        if gid in state['groups']:
            continue
        if spent >= budget:
            raise RuntimeError('Budget exhausted before every group has an evaluated candidate')
        candidate = _seed_candidate()
        candidate['model_id'] = item['model_id']
        sampling = SamplingParams(temperature=candidate['temperature'], top_p=candidate['top_p'], frequency_penalty=candidate['frequency_penalty'])
        cfg = PipelineConfig(model_id=candidate['model_id'], template_id='phase2', strategy_id='single_pass',
                             sampling_id=sampling.sampling_id, instruction_prefix=candidate['instruction'])
        problem = next(p for p in groups[gid] if p.problem_id == item['problem_id'])
        result = evaluate(problem, cfg, 1)
        row = {'config': asdict(cfg), 'config_id': cfg.config_id, 'pass_at_1': float(result[0]),
               'tokens': int(result[1]), 'problem_id': problem.problem_id, 'model_id': cfg.model_id}
        if row['tokens'] <= 0:
            raise ValueError('Initial candidate is missing its evaluation token count')
        state['groups'][gid] = row
        spent += row['tokens']
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(path)
    registry = {}
    fronts = {}
    for gid, row in state['groups'].items():
        cfg = PipelineConfig(**row['config'])
        if cfg.config_id != row['config_id']:
            raise ValueError('Configuration differs from the recorded evaluation')
        registry[cfg.config_id] = cfg
        fronts[gid] = [{'config_id': cfg.config_id, 'model_id': cfg.model_id, 'pass_at_1': row['pass_at_1'],
                        'cost': row['tokens'], 'accepted': True, 'origin': 'evaluated_initial_candidate'}]
    return fronts, registry, spent
