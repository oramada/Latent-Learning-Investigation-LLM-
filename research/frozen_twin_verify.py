"""Replay the simulator witnesses and certify the exposure ceilings."""

from collections import Counter, deque
from itertools import combinations
import json

from .corpus import canonical_json, file_hash, write_json
from .frozen_prior_ordered import ROOT
from .frozen_renderer import FAMILIES, audit, render
from .frozen_twins import ADJ, DEVICE_BUDGET, MAZE_BUDGET, TABLE, digest
from .second_round_wiring import graph


def shortest_choice(world, start, goal, avoid=None):
    distances = {}
    for label, neighbor in world[start].items():
        if neighbor in (start, avoid):
            continue
        queue = deque([(neighbor, 1)])
        visited = {start, neighbor, avoid}
        while queue:
            pos, depth = queue.popleft()
            if pos == goal:
                distances[label] = depth
                break
            for nxt in world[pos].values():
                if nxt not in visited:
                    queue.append((nxt, depth + 1))
                    visited.add(nxt)
    if not distances:
        return None
    choices = [label for label, depth in distances.items() if depth == min(distances.values())]
    return choices[0] if len(choices) == 1 else None


def device_oracle(row, logs):
    motif = tuple(row['public']['motif'])
    rules = tuple(row['public']['rules'])

    def execute(port, values):
        return graph(motif, rules, values, port).execute(TABLE)[0]

    slots = [slot for slot in range(4) if all(execute(slot, trial[:4]) == trial[4] for trial in logs)]
    return {slot: tuple(execute(slot, row[question]['values'])
                       for question in ('question', 'edited_question')) for slot in slots}


def maze_oracle(row, logs):
    known = {}
    for start, action, end in logs:
        nxt = ADJ[start][action]
        assert end in (start, nxt)
        key = tuple(sorted((start, nxt)))
        opened = end == nxt
        assert known.setdefault(key, opened) == opened
    edges = {(s, t) for s, opts in ADJ.items() for t in opts.values() if s < t}
    hidden = {row['witness']['hidden_slot'][0], row['witness']['hidden_slot'][2]}
    assert edges - known.keys() in (set(), {tuple(sorted(hidden))})
    choices = {}
    for world in row['worlds']:
        world = [{int(a):t for a,t in cell.items()} for cell in world]
        if not all((t in world[s].values()) == opened for (s,t),opened in known.items()):
            continue
        s,a,_ = row['witness']['hidden_slot']
        query, edit = row['question'], row['edited_question']
        assert sorted(world[query['start']]) == row['witness']['start_actions']
        assert digest(world) in row['witness']['world_sha256']
        choices[world[s].get(a,s)] = (
            shortest_choice(world, query['start'], query['goal']),
            shortest_choice(world, edit['start'], edit['goal']),
            shortest_choice(world, query['start'], query['goal'], query['avoid']))
    return choices


def verify():
    folder = ROOT / 'panels'
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, expected in manifest['sources'].items():
        assert file_hash(ROOT.parents[1] / 'research' / name) == expected
    receipts = {}
    worlds = {}
    for key, info in manifest['data'].items():
        domain, phase = key.split('-', 1)
        oracle = device_oracle if domain == 'device' else maze_oracle
        budget = DEVICE_BUDGET if domain == 'device' else MAZE_BUDGET
        panel = folder / info['file']
        assert file_hash(panel) == info['sha256']
        counts = Counter()
        lengths = Counter()
        identities = set()
        for row in map(json.loads, panel.open()):
            amb0, amb1 = row['exposure']['ambiguous']
            assert canonical_json(amb0).encode() == canonical_json(amb1).encode()
            assert digest(amb0) == row['witness']['ambiguous_sha256']
            assert len(amb0) == budget
            assert len({len(trial) for trial in amb0}) == 1
            ambiguous = oracle(row, amb0)
            structure = row['targets']['structure']
            assert set(ambiguous) == set(structure) and len(ambiguous) == 2
            assert len({result[0] for result in ambiguous.values()}) == 2
            for twin, logs in enumerate(row['exposure']['informative']):
                assert len(logs) == budget
                assert [i for i,(a,b) in enumerate(zip(amb0, logs, strict=True)) if a != b] == [
                    row['witness']['replaced_index']]
                assert digest(logs) == row['witness']['informative_sha256'][twin]
                candidate = oracle(row, logs)
                expected = (row['targets']['effect'][twin], row['edited_targets']['effect'][twin])
                if domain == 'maze':
                    expected += (row['targets']['avoidance'][twin],)
                    assert Counter(r[1] for r in amb0) == Counter(r[1] for r in logs)
                assert candidate == {structure[twin]: expected}
                lengths[len(canonical_json(logs).encode()) - len(canonical_json(amb0).encode())] += 1
            for family in ('canonical', *FAMILIES):
                tasks = ('effect','structure') if domain == 'device' else ('effect','avoidance')
                for task in tasks:
                    for name in ('question', 'edited_question') if task == 'effect' else ('question',):
                        prompt = render(domain, row[name], task, family)
                        audit(domain, prompt, row[name], task, family)
            counts[row['stratum']] += 1
            identities.update(row['world_hashes'])
        assert sum(counts.values()) == info['pairs']
        if phase != 'train':
            assert len(identities) == 2 * info['pairs']
        worlds[domain, phase] = identities
        receipts[key] = {'pairs_by_stratum':dict(counts), 'records_per_twin':budget,
                         'length_delta_bytes_counts':dict(lengths),
                         'identical_transcripts_with_conflicting_unique_answers':sum(counts.values()),
                         'exact_risk_ceiling_accuracy_ambiguous':.5,
                         'exact_risk_ceiling_accuracy_informative':1.}
    for domain in ('device','maze'):
        phases = [phase for d,phase in worlds if d == domain]
        for a,b in combinations(phases, 2):
            assert not (worlds[domain,a] & worlds[domain,b])
    write_json(ROOT / 'simulator_verification.json', receipts)


if __name__ == '__main__':
    verify()
