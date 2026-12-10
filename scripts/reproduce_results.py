"""Rebuild report tables from saved data, without loading a model or contacting a service."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.llms_for_research.baseline import check_inputs, prediction
from src.llms_for_research.validation import validate_prediction
from check_submission import check_submission
from score_agent_robustness import compare, index


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def sequential_results():
    blocks = {b['bid']: b for b in json.loads((ROOT / 'data/papers/paper_24.json').read_text())['blocks']}
    envs = ['WebShop', 'SearchQA', 'TextCraft', 'AlfWorld', 'BabyAI']
    baseline, sequences = {}, []
    for number in range(252, 257):
        rows = [line.split(' | ') for line in blocks[f'b{number}']['text'].splitlines()[2:]]
        baseline[rows[0][0]] = list(map(float, rows[0][1:]))
        sequences.extend((row[0].split(' + '), list(map(float, row[1:]))) for row in rows[1:])
    pairs = []
    for (up, down), values in sequences:
        ui, di = envs.index(up), envs.index(down)
        pairs.append(dict(upstream=up, downstream=down,
                          upstream_delta=round(values[ui] - baseline[up][ui], 2),
                          downstream_delta=round(values[di] - baseline[down][di], 2)))
    return dict(pairs=pairs, count=len(pairs),
                downstream_nonnegative=sum(p['downstream_delta'] >= 0 for p in pairs),
                mean_upstream_delta=sum(p['upstream_delta'] for p in pairs)/len(pairs),
                mean_downstream_delta=sum(p['downstream_delta'] for p in pairs)/len(pairs))


def reproduce(require_robustness=False):
    data = ROOT / 'data/submission'
    count, problems = check_submission(data)
    if problems:
        raise ValueError('\n'.join(problems))
    metrics = ROOT / 'reports/metrics'
    for name, extra in [('all', []), ('adalora', ['--paper-id', '155']), ('cub', ['--paper-id', '5']), ('rft', ['--paper-id', '24'])]:
        result = subprocess.check_output([sys.executable, str(ROOT/'scripts/score.py'), '--include-corrections', *extra], cwd=ROOT, text=True)
        save(metrics / f'{name}.json', json.loads(result))
    cases = check_inputs(data / 'inputs.jsonl')
    raw = index(data / 'llm_raw.jsonl')
    corrections = {method:index(data / f'{method}_corrected.jsonl') for method in ('llm','agent')}
    for row, paper in cases:
        sid = row['instance_id']
        archived = json.loads((ROOT / 'logs/baseline/kaggle-v1' / f'{sid}.response.json').read_text())
        replayed = prediction(archived['raw_text'], sid, archived['selected_bids'], paper)
        if replayed != raw[sid] or archived['llm_calls'] != 1:
            raise ValueError(f'Archived baseline mismatch: {sid}')
    for method, corrected in corrections.items():
        predictions = index(data / f'{method}_raw.jsonl')
        for sid, row in corrected.items():
            previous = predictions[sid]
            changed = previous['verdict'] != row['verdict'] or set(previous['predicted_eids']) != set(row['supporting_eids']) or previous['rationale_short'] != row['rationale']
            if bool(row['changes_from_raw']) != changed:
                raise ValueError(f'Incorrect changes_from_raw: {method}/{sid}')
    save(metrics / 'rft_sequential.json', sequential_results())
    gold = index(data / 'final_annotations.jsonl')
    traces = {}
    submitted_agent = index(data / 'agent_raw.jsonl')
    for path in ['logs/agent_raw.jsonl', 'logs/kirill/expanded/expanded_12.jsonl']:
        # Historical append-only logs include failed attempts and resumed IDs.
        # Select the last successful trace that exactly matches the submitted reply.
        for line in (ROOT / path).read_text().splitlines():
            row = json.loads(line)
            if row.get('prediction') == submitted_agent.get(row['instance_id']) and 'prediction' in row:
                traces[row['instance_id']] = row
    if traces.keys() != gold.keys():
        raise ValueError('Missing successful source traces for submitted agent replies')
    stage_pairs = []
    for sid, trace in traces.items():
        first = json.loads([c for c in trace['calls'] if c['stage'] == 'verify'][-1]['response']['message']['content'])
        stage_pairs.append(dict(instance_id=sid, preliminary=first['verdict'], final=trace['prediction']['verdict'],
                                gold=gold[sid]['verdict'], calls=len(trace['calls'])))
    save(metrics / 'agent_stages.json', dict(total_calls=sum(p['calls'] for p in stage_pairs), claims=len(stage_pairs), pairs=stage_pairs))
    paths = (ROOT / 'outputs/codex/robustness/originals.jsonl', ROOT / 'data/robustness/predictions.jsonl')
    robustness_done = all(path.exists() for path in paths)
    if robustness_done:
        metadata = json.loads((ROOT / 'outputs/codex/robustness/run.json').read_text())
        for name, expected_hash in metadata['identity']['sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected_hash:
                raise ValueError(f'Experiment input or agent source changed: {name}')
        originals, variants = (index(p) for p in paths)
        manifest = index(ROOT / 'data/robustness/manifest.jsonl', 'variant_instance_id')
        result = compare(manifest, originals, variants, index(data / 'final_annotations.jsonl'))
        for ipath, answers, logname in [('originals.jsonl', originals, 'originals'), ('inputs.jsonl', variants, 'variants')]:
            inputs = index(ROOT / 'data/robustness' / ipath)
            if inputs.keys() != answers.keys():
                raise ValueError('Incomplete paired run')
            logs = index(ROOT / 'logs/codex/robustness' / f'{logname}.jsonl')
            if logs.keys() != inputs.keys():
                raise ValueError('Missing or duplicated traces')
            for row, paper in check_inputs(ROOT / 'data/robustness' / ipath):
                sid = row['instance_id']
                validate_prediction(answers[sid], paper, expected_instance_id=sid)
                trace = logs[sid]
                if trace.get('prediction') != answers[sid] or 'error' in trace:
                    raise ValueError(f'Trace mismatch: {sid}')
                if {c['stage'] for c in trace['calls']} != {'verify', 'self_check'}:
                    raise ValueError(f'Missing agent stages: {sid}')
                for call in trace['calls']:
                    request = call['request']
                    if request['model'] != 'qwen3.5:9b-q4_K_M' or request['think'] is not False:
                        raise ValueError('Model configuration mismatch')
                    options = request['options']
                    if options != dict(temperature=0, seed=42, num_ctx=16384, num_predict=options.get('num_predict')) or options['num_predict'] not in (768,1536):
                        raise ValueError('Generation configuration mismatch')
        for vid, row in manifest.items():
            before, after = originals[row['source_instance_id']], variants[vid]
            pair = next(p for p in result[row['transformation']]['cases'] if p['source'] == row['source_instance_id'])
            pair.update(variant=vid, original_verdict=before['verdict'], variant_verdict=after['verdict'],
                        original_bids=before['predicted_eids'], variant_bids=after['predicted_eids'])
        save(metrics / 'robustness.json', result)
    elif require_robustness:
        raise ValueError('Robustness predictions are not complete')
    print(f'OK: {count} claims; 21 baseline replies reproduced; correction diffs checked; robustness={robustness_done}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-robustness', action='store_true')
    args = parser.parse_args()
    reproduce(args.require_robustness)
