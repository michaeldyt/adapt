#!/usr/bin/env python3
"""Analyze all 60 frozen runs; --validation PARENT --protocol FILE --output NEW.

Uses only nominal/ID success. Confirmation, never onset, selects the common
full-grid budget. This operational diagnostic is not proof of convergence.
"""
import argparse
import json
from pathlib import Path
import statistics

from experiment import (effective_runtime_fingerprint, fresh_directory, load_cells,
                        require, save_json, sha256)


def plateau(curve, protocol):
    rule = protocol['plateau']
    edges = rule['stable_edges_min']
    for start in range(len(curve) - edges):
        suffix = curve[start:]
        high = all(row[s] >= rule['success_min'] for row in suffix for s in ('nominal', 'id'))
        stable = all(abs(b[s] - a[s]) <= rule['absolute_change_max'] + 1e-12
                     for a, b in zip(suffix, suffix[1:]) for s in ('nominal', 'id'))
        if high and stable:
            return {'onset_budget': suffix[0]['budget'],
                    'confirmation_budget': suffix[edges]['budget']}
    return {'onset_budget': None, 'confirmation_budget': None}


def analyze(validation, protocol_path, output):
    protocol = json.loads(Path(protocol_path).read_text())
    require(protocol['methods'] == ['film', 'learned'] and protocol['training_seeds'] == [0, 1, 2]
            and protocol['budgets'] == list(range(200000, 2000001, 200000)), 'Unexpected study design')
    require(protocol['plateau']['success_min'] == .95
            and protocol['plateau']['absolute_change_max'] == .02
            and protocol['plateau']['stable_edges_min'] == 2
            and protocol['plateau']['require_terminal_suffix'] is True,
            'Unexpected plateau rule')
    cells = load_cells(protocol['validation_cells'])
    original = load_cells(protocol['full_cells'])
    require(cells == [c for c in original if c['split'] in ('nominal', 'id')]
            and len(cells) == 9, 'Validation must use original nine nominal/ID cells')
    validation = Path(validation)
    selection = json.loads((validation.parent / 'checkpoint_selection.json').read_text())
    snapshot = json.loads((validation.parent / 'pretraining_snapshot.json').read_text())
    require(snapshot['protocol_sha256'] == sha256(protocol_path), 'Protocol changed')
    require(snapshot['validation_cells_sha256'] == sha256(protocol['validation_cells']), 'Cells changed')
    selected = {r['run_id']: r for r in selection['checkpoints']}
    expected = {f'{m}-s{s}-b{b}' for m in protocol['methods']
                for s in protocol['training_seeds'] for b in protocol['budgets']}
    require(set(selected) == expected and len(selection['checkpoints']) == 60, 'Incomplete checkpoint selection')
    require({p.name for p in validation.iterdir() if p.is_dir()} == expected, 'Expected exactly 60 validation runs')
    curves = {}
    hashes = {}
    reference = None
    for method in protocol['methods']:
        for seed in protocol['training_seeds']:
            curve = []
            for budget in protocol['budgets']:
                name = f'{method}-s{seed}-b{budget}'
                path = validation / name / 'summary.json'
                run = json.loads(path.read_text())
                chosen = selected[name]
                require(run['run_id'] == name and run['method'] == method and run['train_seed'] == seed
                        and run['eval_seed'] == 1000 + seed, f'Unpaired run: {name}')
                require(run.get('context_intervention', 'correct') == 'correct',
                        f'Checkpoint convergence requires correct context: {name}')
                for key in ('action_mode', 'device', 'episodes_per_cell', 'episode_protocol', 'episode_selection'):
                    require(run[key] == protocol[key], f'Unexpected {key}: {name}')
                require(run['grid'] == cells, f'Unexpected grid: {name}')
                fingerprint = effective_runtime_fingerprint(run)
                require(fingerprint == (protocol['runtime_fingerprint_scheme'], snapshot['runtime']['env_runtime_sha256']),
                        f'Runtime mismatch: {name}')
                comparison = (run['time_scale'], run['capture_frame_rate'], run['normalization'])
                reference = comparison if reference is None else reference
                require(comparison == reference and run['normalization'] == 'frozen; no calls to update_normalization',
                        'Incomparable frozen evaluation')
                require(Path(run['checkpoint']).resolve() == Path(chosen['checkpoint']).resolve()
                        and run['checkpoint_sha256'] == chosen['sha256'] == sha256(chosen['checkpoint']),
                        f'Checkpoint mismatch: {name}')
                require(chosen['budget'] == budget and abs(chosen['actual_step'] - budget) <= protocol['checkpoint_max_deviation'],
                        f'Checkpoint step mismatch: {name}')
                require(len(run['cells']) == len(cells), f'Incomplete cells: {name}')
                for cell, definition in zip(run['cells'], cells):
                    require(all(cell[k] == v for k, v in definition.items()), 'Cell definition mismatch')
                    require(cell['episodes'] == 50 and all(type(cell[k]) is int and cell[k] >= 0
                            for k in ('success', 'fall', 'timeout'))
                            and sum(cell[k] for k in ('success', 'fall', 'timeout')) == 50
                            and cell['success_rate'] == cell['success'] / 50, 'Invalid episode counts')
                    require(cell['frozen_state_unchanged'] is True
                            and cell['episode_protocol'] == protocol['episode_protocol']
                            and cell['episode_selection'] == protocol['episode_selection'], 'Nonfrozen/protocol mismatch')
                curve.append({'budget': budget, 'actual_step': chosen['actual_step'],
                              **{split: statistics.mean(c['success_rate'] for c in run['cells'] if c['split'] == split)
                                 for split in ('nominal', 'id')}})
                hashes[name] = sha256(path)
            curves[(method, seed)] = curve
    seeds = [{'method': m, 'train_seed': s, 'curve': curves[(m, s)], **plateau(curves[(m, s)], protocol)}
             for m in protocol['methods'] for s in protocol['training_seeds']]
    methods = []
    for method in protocol['methods']:
        curve = [{'budget': b, **{split: statistics.mean(curves[(method, seed)][i][split]
                   for seed in protocol['training_seeds']) for split in ('nominal', 'id')}}
                 for i, b in enumerate(protocol['budgets'])]
        methods.append({'method': method, 'curve': curve, **plateau(curve, protocol)})
    confirmations = [m['confirmation_budget'] for m in methods]
    common = max(confirmations) if all(v is not None for v in confirmations) else None
    report = {'runs': 60, 'episodes': 27000, 'protocol_sha256': sha256(protocol_path),
              'runtime': snapshot['runtime'], 'summary_sha256': hashes, 'seeds': seeds, 'methods': methods,
              'common_confirmation_budget': common, 'ood_used_for_selection': False,
              'context_intervention': 'correct',
              'interpretation': protocol['interpretation']}
    directory = fresh_directory(output)
    save_json(directory / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    analyze(args.validation, args.protocol, args.output)


if __name__ == '__main__':
    main()
