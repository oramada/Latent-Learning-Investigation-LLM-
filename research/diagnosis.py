"""Trace-free frozen-backbone diagnosis and development shortcut audits."""

import argparse
import json
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .corpus import digest, file_hash, write_json
from .lexicon import SyntheticTokenizer
from .model import Decoder, ModelConfig
from .natural import PhysicsTokenizer, deserialize_diagnosis
from .physics import Diagnosis as PhysicsDiagnosis, PARAMETERS as PHYSICS_PARAMETERS
from .synthetic import ALPHABET, Change, Device, Diagnosis, LEAVES, RULES


@dataclass(frozen=True)
class Panel:
    ids: tuple[str, ...]
    cases: tuple[Diagnosis | PhysicsDiagnosis, ...]
    pairs: tuple[tuple[int, int], ...]

    @property
    def labels(self) -> torch.Tensor:
        return torch.tensor([case.label for case in self.cases], dtype=torch.long)


def from_json(payload: dict) -> Diagnosis:
    device = payload['device']
    original = Device(tuple(device['motif']), tuple(device['wiring']), tuple(device['inputs']))
    return Diagnosis(original, payload['factual'], payload['observed'],
                     tuple(Change(**entry) for entry in payload['alternatives']), payload['label'])


def load_panel(path: Path, *, physics: bool = False, decoder=None) -> Panel:
    ids, cases, pairs = [], [], []
    decode = decoder or (deserialize_diagnosis if physics else from_json)
    for raw in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(raw)
        ids.append(row['id'])
        cases.append(decode(row['case']))
        if row['rewired'] is not None:
            pairs.append((len(cases) - 1, len(cases)))
            ids.append(row['id'] + '-rewired')
            cases.append(decode(row['rewired']))
    return Panel(tuple(ids), tuple(cases), tuple(pairs))


def _one_hot(value: int, size: int) -> list[float]:
    return [float(index == value) for index in range(size)]


def _physics_features(case: PhysicsDiagnosis, *, candidate_only: bool, hide_wiring: bool):
    names = tuple(PHYSICS_PARAMETERS)
    result = []
    for change in case.alternatives:
        field = names.index(change.field)
        mask = _one_hot(field, len(names))
        value = float(change.setting)
        features = mask + [x * value for x in mask]
        if not candidate_only:
            visible = not hide_wiring or change.field in {'mass', 'entry_speed', 'brake'}
            delta = value - float(getattr(case.apparatus, change.field)) if visible else 0.0
            speed_change, distance_change = (float(b - a) for a, b in zip(case.factual, case.observed))
            features += [x * delta for x in mask]
            features += [x * delta * speed_change for x in mask]
            features += [x * delta * distance_change for x in mask]
            if not hide_wiring:
                features += [x * float(getattr(case.apparatus, field) != 0) for x in mask
                             for field in ('drop', 'compression', 'push_force')]
        result.append(features)
    return result


def simple_features(panel: Panel, *, candidate_only: bool = False, hide_wiring: bool = False) -> torch.Tensor:
    """One-hot candidate, site, outcome and interactions for shortcut detection."""
    rows = []
    for case in panel.cases:
        if isinstance(case, PhysicsDiagnosis):
            rows.append(_physics_features(case, candidate_only=candidate_only, hide_wiring=hide_wiring))
            continue
        features = []
        device = case.device
        for change in case.alternatives:
            site = LEAVES.index(change.leaf)
            alphabet = len(ALPHABET)
            candidate = (_one_hot(site, len(LEAVES)) + _one_hot(change.value, alphabet)
                         + _one_hot(site * alphabet + change.value, len(LEAVES) * alphabet))
            if not candidate_only:
                original = device.inputs[site]
                delta = (change.value - original) % alphabet
                output_delta = (case.observed - case.factual) % alphabet
                candidate += _one_hot(original, alphabet) + _one_hot(delta, alphabet)
                candidate += _one_hot(delta * alphabet + output_delta, alphabet ** 2)
                candidate += _one_hot(change.value * alphabet + case.observed, alphabet ** 2)
                candidate += _one_hot(site * alphabet + case.observed, len(LEAVES) * alphabet)
                if not hide_wiring:
                    slot = device.wiring.index(change.leaf)
                    rule = device.motif[1 + slot // 2]
                    candidate += _one_hot(slot, len(LEAVES)) + _one_hot(rule * alphabet + delta, len(RULES) * alphabet)
            features.append(candidate)
        rows.append(features)
    return torch.tensor(rows, dtype=torch.float32)


@torch.inference_mode()
def frozen_features(model: Decoder, panel: Panel, tokenizer: SyntheticTokenizer | PhysicsTokenizer, *, batch: int, device: torch.device,
                    candidate_only: bool = False, hide_wiring: bool = False) -> torch.Tensor:
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('diagnosis expects a frozen evaluation-mode backbone')
    query = tokenizer.vocabulary.index('<QUERY>')
    pad = tokenizer.vocabulary.index('<PAD>')
    prompts = [tokenizer.encode(case.prompt(candidate, candidate_only=candidate_only,
                                            hide_wiring=hide_wiring)) + (query,)
               for case in panel.cases for candidate in case.alternatives]
    results = []
    for index in range(0, len(prompts), batch):
        chunk = prompts[index:index + batch]
        last = torch.tensor([len(row) - 1 for row in chunk], device=device)
        length = max(map(len, chunk))
        ids = torch.tensor([row + (pad,) * (length - len(row)) for row in chunk], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            state = model.hidden(ids)
        result = state[torch.arange(len(chunk), device=device), last, :].float().cpu()
        results.append(result)
    return torch.cat(results).reshape(len(panel.cases), 3, -1)


def fit(features: torch.Tensor, labels: torch.Tensor, regularization: float) -> torch.Tensor:
    """Fit a shared candidate score by regularized multinomial log loss."""
    inputs = features - features.mean(dim=1, keepdim=True)
    weight = torch.zeros(inputs.shape[-1], dtype=inputs.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight], max_iter=65, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(inputs @ weight, labels) + regularization * weight.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach()


def credit(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    highest = scores.amax(dim=1, keepdim=True)
    ties = scores == highest
    return ties[torch.arange(len(labels)), labels].float() / ties.sum(dim=1)


def evaluate(weight: torch.Tensor, features: torch.Tensor, panel: Panel, *, audit: bool = False) -> dict:
    scores = features @ weight
    credits = credit(scores, panel.labels)
    members = {other for _, other in panel.pairs}
    primary = [index for index in range(len(credits)) if index not in members]
    result = {'accuracy': credits[primary].mean().item(), 'cases': len(primary)}
    if panel.pairs:
        combinations = torch.tensor(panel.pairs)
        result['rewiring_pairs'] = len(combinations)
        result['rewiring_joint_credit'] = credits[combinations].prod(dim=1).mean().item()
        result['rewiring_both_strictly_correct'] = (credits[combinations] == 1).all(dim=1).float().mean().item()
    if audit:
        for permutation in permutations(range(3)):
            expected = scores[:, permutation]
            actual = features[:, permutation] @ weight
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        result['all_candidate_permutations_preserve_scores'] = True
        result['per_case'] = [{'id': case_id, 'scores': row.tolist(), 'label': case.label, 'credit': value.item()}
                              for case_id, row, case, value in zip(panel.ids, scores, panel.cases, credits)]
    return result


def label_curve(panels: tuple[Panel, Panel, Panel], features: tuple[torch.Tensor, ...], *,
                budgets: tuple[int, ...], draws: tuple[int, ...], penalties: tuple[float, ...],
                target: float | None, raw: bool) -> dict:
    if tuple(sorted(set(budgets))) != budgets or min(budgets) < 1 or max(budgets) > len(panels[0].cases):
        raise ValueError('label grid must be strictly increasing and fit the training panel')
    if not draws or not penalties or min(penalties) <= 0:
        raise ValueError('readout requires seeded draws and positive penalties')
    labels, validation, audit = panels
    x_labels, x_validation, x_audit = features
    runs = []
    for seed in draws:
        indices = Random(seed).sample(range(len(labels.cases)), max(budgets))
        curve = []
        for count in budgets:
            examples = indices[:count]
            fitted = [(penalty, fit(x_labels[examples], labels.labels[examples], penalty)) for penalty in penalties]
            selected = min(fitted, key=lambda pair: (F.cross_entropy(x_validation @ pair[1], validation.labels).item(), pair[0]))
            result = evaluate(selected[1], x_audit, audit, audit=raw)
            curve.append({'labels': count, 'sample_sha256': digest([labels.ids[i] for i in examples]),
                          'penalty': selected[0], **result})
        record = {'draw_seed': seed, 'curve': curve}
        if target is not None:
            first = next((point['labels'] for point in curve if point['accuracy'] >= target), None)
            record.update(target=target, first_crossing=first, attained=first is not None,
                          capped_labels=first if first is not None else max(budgets))
        runs.append(record)
    return {'draws': runs, 'mean_accuracy': {count: sum(run['curve'][i]['accuracy'] for run in runs) / len(runs)
                                            for i, count in enumerate(budgets)}}


def _model(run: Path, checkpoint: Path, device: torch.device) -> tuple[Decoder, dict]:
    metadata = json.loads((run / 'run.json').read_text())
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['run_id'] != digest(metadata):
        raise ValueError('checkpoint provenance mismatch')
    model = Decoder(ModelConfig(**metadata['model']))
    model.load_state_dict(state['model'])
    model.to(device).requires_grad_(False).eval()
    return model, state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--checkpoint', type=int, action='append')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--budget', type=int, action='append')
    parser.add_argument('--draw', type=int, action='append')
    parser.add_argument('--target', type=float)
    parser.add_argument('--raw', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    if args.cpu_threads < 1:
        parser.error('readout must use at least one CPU thread')
    torch.set_num_threads(args.cpu_threads)
    lexicon = json.loads((args.corpus / 'tokenizer.json').read_text())
    physics = lexicon['kind'] == 'physics lexemes with UTF-8 byte fallback'
    tokenizer = (PhysicsTokenizer if physics else SyntheticTokenizer)(tuple(lexicon['vocabulary']))
    panels = tuple(load_panel(args.corpus / f'development-{part}.jsonl', physics=physics)
                   for part in ('labels', 'validation', 'audit'))
    default_grid = (8, 16, 32, 64, 128, 256) if physics else (8, 16, 32, 64, 128, 256, 512)
    settings = dict(budgets=tuple(args.budget or default_grid),
                    draws=tuple(args.draw or (411, 723, 998)), penalties=(0.001, 0.01, 0.1),
                    target=args.target, raw=args.raw)
    modes = {'full': {}, 'candidate-only': {'candidate_only': True}, 'wiring-ablated': {'hide_wiring': True}}
    report = {'corpus_manifest_sha256': file_hash(args.corpus / 'manifest.json'), 'readout': settings,
              'cpu_threads': torch.get_num_threads(),
              'phase': 'ordinary-language development' if physics else 'synthetic development', 'results': {}}
    if args.run is None:
        report['results'] = {mode: label_curve(panels, tuple(simple_features(panel, **options) for panel in panels), **settings)
                             for mode, options in modes.items()}
    else:
        device = torch.device(args.device)
        snapshots = ([args.run / f'checkpoint-{step:06}.pt' for step in args.checkpoint]
                     if args.checkpoint else sorted(args.run.glob('checkpoint-*.pt')))
        if not snapshots:
            parser.error('no checkpoints selected')
        for snapshot in snapshots:
            model, state = _model(args.run, snapshot, device)
            curves = {}
            for mode, options in modes.items():
                features = tuple(frozen_features(model, panel, tokenizer, batch=args.batch, device=device, **options)
                                 for panel in panels)
                curves[mode] = label_curve(panels, features, **settings)
            report['results'][state['step']] = {'checkpoint_sha256': file_hash(snapshot), 'run_id': state['run_id'],
                                                'emitted_tokens': state['emitted_tokens'], 'curves': curves}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps({'output': str(args.output), 'results': list(report['results'])}, indent=2))


if __name__ == '__main__':
    main()
