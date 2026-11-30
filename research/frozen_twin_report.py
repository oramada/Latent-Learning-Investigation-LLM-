"""Verify and summarize the sealed frozen-learner confirmation."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import t

from .corpus import file_hash, write_json
from .frozen_prior_ordered import ROOT
from .frozen_renderer import FAMILIES
from .frozen_twins import rng_for

MAIN_FAMILIES = FAMILIES[2:8]
REPAIR_FAMILIES = FAMILIES[-2:]
METRICS = ROOT / 'metrics'


def read(path):
    return json.loads(path.read_text())


def csv_rows(filename, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'Empty table {filename}')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (METRICS / filename).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    return float(np.mean(values))


def check_rows(path, receipt, spec, panels):
    assert file_hash(path) == receipt['predictions_sha256']
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == receipt['rows']
    assert all((r['domain'], r['seed']) == (spec['domain'], spec['seed']) for r in rows)
    commitments = defaultdict(set)
    for r in rows:
        assert r['correct'] == (r['prediction'] == r['expected'])
        key = (r['dataset'], r['pair'])
        assert r['pair'] in panels[r['domain'], r['dataset']]
        state_key = r['world_twin'] if r['evidence'] == 'informative' else 'both'
        assert r['frozen_state_sha256'] and r['late_query_sha256']
        commitments[key, r['evidence'], state_key].add(
            (r['frozen_state_sha256'], r['late_query_sha256']))
        if r['method'] == 'full_world_oracle':
            assert r['correct']
        if r['method'] == 'exact_replay' and r['evidence'] == 'informative':
            assert r['correct']
    assert all(len(hashes) == 1 for hashes in commitments.values())
    for dataset, pair in {item[0] for item in commitments}:
        key = (dataset, pair)
        arms = [next(iter(commitments[key, arm, twin])) for arm, twin in
                [('ambiguous', 'both'), ('informative', 0), ('informative', 1)]]
        assert len({query for _, query in arms}) == 1
    return rows


def intervals(matrix, strata):
    n = matrix.shape[0]
    seed_effects = matrix.mean(axis=1)
    point = average(seed_effects)
    radius = float(t.ppf(.975, n - 1) * np.std(seed_effects, ddof=1) / np.sqrt(n))
    rng = np.random.default_rng(918725)
    pair_effect = matrix.mean(axis=0)
    draws = np.zeros(5000)
    for stratum in sorted(set(strata)):
        idx = np.flatnonzero(np.asarray(strata) == stratum)
        draws += pair_effect[rng.choice(idx, (5000, len(idx)), replace=True)].sum(axis=1)
    low, high = np.quantile(draws / len(pair_effect), [.025, .975])
    return point, point - radius, point + radius, float(low), float(high), seed_effects


def contrast(records, series, lhs, rhs, tier, name, domain, task, selected=None, strict=False):
    """Each side lists equally weighted evidence/method/wording selections."""
    values = []
    for conditions in (lhs, rhs):
        items = [records[series, domain, task, *condition] for condition in conditions]
        shared = set.intersection(*(set(item) for item in items))
        values.append({key: average([float(item[key]['correct']) for item in items]) for key in shared})
    shared = set(values[0]) & set(values[1])
    if selected is not None:
        shared = {key for key in shared if key[1] == selected}
    paired = defaultdict(dict)
    for key in shared:
        seed, stratum, pair, twin = key
        paired[seed, stratum, pair][twin] = [v[key] for v in values]
    deltas = {}
    side_scores = {}
    twin_count = {}
    for key, twins in paired.items():
        if strict and len(twins) < 2:
            continue
        scores = np.asarray(list(twins.values()))
        pair_scores = scores.prod(axis=0) if strict else scores.mean(axis=0)
        side_scores[key] = pair_scores
        deltas[key] = pair_scores[0] - pair_scores[1]
        twin_count[key] = len(twins)
    seeds = sorted({key[0] for key in deltas})
    pairs = sorted({key[1:] for key in deltas})
    assert len(seeds) == 6 and len(deltas) == len(seeds) * len(pairs), (domain, task, name, selected)
    matrix = np.array([[deltas[seed, *pair] for pair in pairs] for seed in seeds])
    sides = np.array([[side_scores[seed, *pair] for pair in pairs] for seed in seeds])
    members = sum(twin_count[seeds[0], *pair] for pair in pairs)
    estimate, sl, sh, pl, ph, per_seed = intervals(matrix, [pair[0] for pair in pairs])
    row = dict(domain=domain, task=task, panel=series, tier=tier, contrast=name,
               stratum=selected or 'all', scoring='strict_pair' if strict else 'member',
               pairs=len(pairs), eligible_members=members, seeds=len(seeds), left=average(sides[:, :, 0]),
               right=average(sides[:, :, 1]), estimate=estimate,
               seed_ci_low=sl, seed_ci_high=sh, pair_ci_low=pl, pair_ci_high=ph,
               unit='accuracy proportion', seed_interval_unit='training seed',
               case_interval_unit='stratified pair', lhs=repr(lhs), rhs=repr(rhs))
    breakdown = [row | {'seed':seed, 'estimate':float(delta),
                         'left':average(sides[i, :, 0]), 'right':average(sides[i, :, 1])}
                 for i, (seed, delta) in enumerate(zip(seeds, per_seed, strict=True))]
    return row, breakdown, matrix


def summarize_groups(groups):
    for key, group in sorted(groups.items()):
        pairs = defaultdict(list)
        for r in group:
            pairs[r['pair']].append(r)
        complete = [rows for rows in pairs.values() if len(rows) == 2]
        factual = [r for r in group if r.get('score_vector')]
        counter = [r for r in group if r.get('counterfactual_expected') is not None]
        switches = [rows for rows in complete if all(
            r.get('counterfactual_expected') is not None and
            r['counterfactual_expected'] != r['expected'] for r in rows)]
        out = dict(zip(('domain', 'seed', 'panel', 'stratum', 'task', 'evidence', 'method',
                        'wording', 'fitting_groups'), key, strict=True))
        out.update(n=len(group), correct=sum(r['correct'] for r in group),
                   accuracy=average([r['correct'] for r in group]), n_pairs=len(complete),
                   strict_correct=sum(all(r['correct'] for r in rows) for rows in complete),
                   missing=sum(r['prediction'] is None for r in group),
                   counterfactual_n=len(counter), counterfactual_correct=sum(
                        bool(r.get('counterfactual_correct')) for r in counter),
                   directional_pairs=len(switches), directional_pairs_correct=sum(
                        all(r.get('counterfactual_correct') for r in rows) for rows in switches))
        if factual:
            distributions = []
            for r in factual:
                ids = r.get('score_labels', range(len(r['score_vector'])))
                distributions.append((r['expected'], dict(zip(ids, r['score_vector'], strict=True))))
            nll = [-np.log(np.clip(scores.get(answer, 0), 1e-8, 1)) for answer, scores in distributions]
            brier = [sum((prob - (label == answer)) ** 2 for label, prob in scores.items())
                     + (answer not in scores) for answer, scores in distributions]
            out.update(score_n=len(factual), nll=average(nll), brier=average(brier),
                       exact_score_ties=sum(r['score_vector'].count(max(r['score_vector'])) > 1
                                            for r in factual))
        for field in ('steps', 'mean_nll', 'mean_brier', 'transition_accuracy', 'parser_exact'):
            observed = [r[field] for r in group if r.get(field) is not None]
            if observed:
                out[field] = average(observed)
        yield out


def analyze():
    folder = ROOT / 'confirmation-assay'
    plan = read(folder / 'run_protocol.json')
    ledger = read(folder / 'run-ledger.json')
    assert plan['final_analysis_sha256'] == file_hash(ROOT / 'confirmation_protocol.md')
    assert ledger.keys() == plan['checkpoints'].keys()
    train_plan = ROOT / 'confirmation' / 'run_protocol.json'
    train_ledger = read(train_plan.with_name('run-ledger.json'))
    assert train_ledger.keys() == ledger.keys()
    panels = {}
    fit_data = {}
    for name, info in plan['data'].items():
        path = ROOT / 'panels' / info['file']
        assert file_hash(path) == info['sha256']
        domain, panel = name.split('-', 1)
        with path.open() as handle:
            panel_rows = list(map(json.loads, handle))
        meta = {r['pair']:r['stratum'] for r in panel_rows}
        if panel == 'fit':
            fit_data[domain] = panel_rows
        assert len(meta) == info['pairs']
        panels[domain, panel] = meta

    groups = defaultdict(list)
    records = defaultdict(dict)
    edit_pairs = defaultdict(dict)
    costs = []
    fitted_labels = {}
    for key, receipt in ledger.items():
        spec = plan['checkpoints'][key]
        assert receipt['state'] == 'scored' and receipt['checkpoint_sha256'] == spec['checkpoint_sha256']
        assert receipt['protocol_sha256'] == file_hash(folder / 'run_protocol.json')
        assert spec['training_protocol_sha256'] == file_hash(train_plan)
        assert spec['checkpoint_sha256'] == train_ledger[key]['checkpoint_sha256']
        rows = check_rows(folder / 'predictions' / f'{key}.parquet', receipt, spec, panels)
        costs.append(train_ledger[key] | {'run':key, **receipt['evaluation_wall_seconds_by_panel'],
                                        'evaluation_gpu':receipt['gpu'], 'prediction_rows':len(rows)})
        for r in rows:
            domain, seed, panel, stratum, task, arm, method, wording = (
                r[k] for k in ('domain', 'seed', 'dataset', 'stratum', 'task',
                               'evidence', 'method', 'wording'))
            budget = r.get('fitting_groups') or 0
            if budget and method.startswith('probe_'):
                fit_key = (domain, seed, task, budget)
                if fit_key not in fitted_labels:
                    selection = list(fit_data[domain])
                    rng_for('sealed fitting draw', seed, domain, task).shuffle(selection)
                    fitted_labels[fit_key] = sorted({target for example in selection[:budget]
                                                     for target in example['targets'][task]})
                r['score_labels'] = fitted_labels[fit_key]
                assert len(r['score_vector']) == len(r['score_labels'])
            pair, twin = r['pair'], r['world_twin']
            assert panels[domain, panel][pair] == stratum
            groups[domain, seed, panel, stratum, task, arm, method, wording, budget].append(r)
            if method in ('direct', 'direct_meaning_edit') and task == 'effect':
                edit_pairs[domain, seed, panel, stratum, arm, wording, pair, twin][method] = r
            index = (panel, domain, task, arm, method, wording, budget)
            member = (seed, stratum, pair, twin)
            assert member not in records[index], (index, member)
            records[index][member] = r

    aggregate = list(summarize_groups(groups))
    for r in aggregate:
        if r['method'] in ('exact_replay', 'direct', 'empty_history', 'learned_graph') and r["evidence"] == "ambiguous" and r["task"] in ("effect", "structure"):
            assert r['correct'] <= r['n'] / 2 and r['strict_correct'] == 0, r
    main, seed_rows, edit_rows, between_strata = [], [], [], []
    for key, pair in sorted(edit_pairs.items()):
        edit = pair.get('direct_meaning_edit')
        if not edit or not edit['reference_changes']:
            continue
        fact = pair['direct']
        edit_rows.append(dict(zip(('domain','seed','panel','stratum','evidence','wording','pair','twin'),key,
                                  strict=True)) | {'factual_correct':fact['correct'],
                                     'edited_correct':edit['correct'],
                                     'joint_correct':fact['correct'] and edit['correct']})

    def direct(arm, names):
        return [(arm, 'direct', name, 0) for name in names]

    def fixed(method, budget=0):
        return [('informative', method, 'canonical', budget)]

    def add(panel, lhs, rhs, tier, name, domain, task='effect', strict=False):
        strata = sorted(set(panels[domain, panel].values()))
        matrices = {}
        for stratum in [None, *strata]:
            row, breakdown, matrix = contrast(records, panel, lhs, rhs, tier, name, domain, task, stratum, strict)
            main.append(row)
            seed_rows.extend(breakdown)
            matrices[stratum] = matrix
        if task == 'effect' and tier in ('primary','repair') and not strict and len(strata) == 2:
            left, right = (matrices[stratum] for stratum in strata)
            effects = left.mean(axis=1) - right.mean(axis=1)
            point = average(effects)
            size = len(effects)
            radius = float(t.ppf(.975, size - 1) * np.std(effects, ddof=1) / np.sqrt(size))
            rng = np.random.default_rng(725192)
            boot = []
            for mat in (left,right):
                values = mat.mean(axis=0)
                boot.append(values[rng.integers(len(values), size=(5000,len(values)))].mean(axis=1))
            case_low,case_high = np.quantile(boot[0]-boot[1], [.025,.975])
            between_strata.append(dict(domain=domain, panel=panel, contrast=name,
                left_stratum=strata[0], right_stratum=strata[1], left_pairs=left.shape[1],
                right_pairs=right.shape[1], seeds=size, estimate=point,
                seed_ci_low=point-radius, seed_ci_high=point+radius,
                pair_ci_low=case_low, pair_ci_high=case_high))

    for domain in ('device', 'maze'):
        familiar = direct('informative', ['familiar'])
        add('test', familiar, direct('ambiguous', ['familiar']), 'primary', 'evidence', domain)
        add('test', familiar, direct('informative', MAIN_FAMILIES), 'primary', 'access', domain)
        if domain == 'device':
            add('test', familiar, direct('ambiguous', ['familiar']), 'secondary', 'evidence', domain, strict=True)
            # Each wording's strict result is calculated directly from both predictions in the raw table.
        for family in MAIN_FAMILIES:
            add('test', familiar, direct('informative', [family]), 'secondary', f'access_{family}', domain)
            others = [name for name in MAIN_FAMILIES if name != family]
            add('test', familiar, direct('informative', others), 'sensitivity', f'access_without_{family}', domain)
        tasks = ('effect', 'structure') if domain == 'device' else ('effect', 'structure', 'avoidance')
        for task in tasks:
            for control in ('sham','wrong','irrelevant'):
                tier = 'primary' if task == 'effect' else 'secondary'
                add('test', fixed('feature_correct'), fixed(f'feature_{control}'), tier,
                    f'intervention_correct_minus_{control}', domain, task)
            add('test', fixed('feature_restore'), fixed('feature_mask'), 'secondary', 'restoration', domain, task)
            for budget in (8,32):
                for feature in ('probability','hidden','combined'):
                    add('test', fixed(f'probe_{feature}',budget), fixed('probe_input_only',budget),
                        'secondary', f'{feature}_over_input_{budget}', domain, task)
        if domain == 'device':
            for control in ('sham','wrong','irrelevant','erase'):
                method = f'neural_{control}'
                if records['test',domain,'effect','informative',method,'canonical',0]:
                    add('test', fixed('neural_restore'), fixed(method), 'secondary',
                        f'neural_restore_minus_{control}', domain)
        for control in ('direct','repair_ablation'):
            for names in (REPAIR_FAMILIES, ('familiar',), *((name,) for name in REPAIR_FAMILIES)):
                side = lambda label: [('informative', label, name, 0) for name in names]
                name = f'repair_over_{control}_' + ('fresh' if len(names) == 2 else names[0])
                add('repair-test', side('repaired_readout'), side(control), 'repair', name, domain)

    METRICS.mkdir(exist_ok=True)
    csv_rows('primary_contrasts.csv', main)
    csv_rows('per_seed_or_cluster.csv', seed_rows)
    csv_rows('absolute_by_seed_stratum.csv', aggregate)
    csv_rows('meaning_edits.csv', edit_rows)
    csv_rows('compute.csv', costs)
    csv_rows('differences_between_strata.csv', between_strata)
    write_json(METRICS / 'verification.json', {'jobs':len(costs), 'items':sum(c['prediction_rows'] for c in costs),
                  'pairs':{f'{d}-{p}':len(ids) for (d,p),ids in panels.items()},
                  'verified':['checkpoint and prediction hashes', 'oracle correctness',
                              'same late-query hash across twins and arms',
                              'same frozen-state hash for ambiguous twins',
                              '50% member and 0% strict ceiling for ambiguous evidence readers']})
    return main


if __name__ == '__main__':
    analyze()
