"""Score registered predictions from audited checkpoints and frozen diagnosis panels."""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .analysis import validate_training
from .challenge import score
from .corpus import digest, file_hash, write_json
from .diagnosis import _model, frozen_features, label_curve, load_panel
from .final_evaluation import load_reserved
from .lexicon import SyntheticTokenizer
from .natural import PhysicsTokenizer


@dataclass(frozen=True)
class AuthoredCase:
    observation: str
    alternatives: tuple[str, ...]
    label: int

    @classmethod
    def decode(cls, row: dict) -> 'AuthoredCase':
        choices = tuple(row['alternatives'])
        if len(choices) != 3 or len(set(choices)) != 3 or row['label'] not in range(3):
            raise ValueError('expected three distinct candidates and one valid label')
        return cls(row['prompt'], choices, row['label'])

    def prompt(self, alternative: str, *, candidate_only: bool = False, hide_wiring: bool = False) -> str:
        if hide_wiring:
            raise ValueError('authored cases require an explicit wiring-ablation panel')
        return alternative if candidate_only else f'{self.observation} {alternative}'


def audit_target(registration: dict, target: dict, runs: Path) -> dict:
    settings = target['evaluation']
    corpus_id = target['corpus_id']
    corpus = registration['corpora'][corpus_id]
    if settings['environment'] not in {'synthetic', 'ordinary-language'}:
        raise ValueError('unknown evaluation environment')
    seeds = settings['seeds']
    budgets = settings['label_grid']
    step = settings['checkpoint_step']
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError('need two or more independently initialized blocks')
    if target['label_budget'] not in budgets or step < 1:
        raise ValueError('invalid primary checkpoint or label budget')
    arms = list(corpus['mean_scores'])
    started_at = datetime.fromisoformat(registration['registered_at_utc'])
    identity = {'registration_sha256': registration['registration_sha256'], 'corpus_id': corpus_id,
                'serialized_sha256': corpus['serialized_sha256'], 'registered_at_utc': registration['registered_at_utc']}
    exposure = settings['checkpoint_tokens']
    for seed in seeds:
        for arm in arms:
            run = runs / f'{seed}-{arm}'
            metadata = json.loads((run / 'run.json').read_text())
            if (metadata['challenge'] != identity or metadata['arm'] != arm
                    or metadata['training']['seed'] != seed or metadata['parameter_count'] != settings['parameter_count']
                    or datetime.fromisoformat(metadata['training_started_at_utc']) <= started_at):
                raise ValueError(f'run provenance differs from registration: {run}')
            with (run / 'training.jsonl').open() as lines:
                checkpoint_matches = [log['emitted_tokens'] for line in lines
                                      if (log := json.loads(line))['step'] == step]
            if checkpoint_matches != [exposure] or not (run / f'checkpoint-{step:06d}.pt').is_file():
                raise ValueError(f'registered checkpoint or token exposure unavailable: {run}')
    return validate_training(runs, arms, seeds)


@torch.inference_mode()
def suffix_loss(model, rows: list[dict], arm: str, pad: int, device) -> dict:
    per_document = []
    for start in range(0, len(rows), 32):
        chunk = rows[start:start + 32]
        length = max(len(row['arms'][arm]) for row in chunk)
        tokens = torch.tensor([row['arms'][arm] + [pad] * (length - len(row['arms'][arm]))
                               for row in chunk], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.float().transpose(1, 2), tokens[:, 1:], reduction='none')
        for index, row in enumerate(chunk):
            # The final delimiter is part of the record. The document EOS is
            # excluded as it marks a shared boundary rather than record content.
            first = row['source_tokens'] - 1
            last = len(row['arms'][arm]) - 2
            if not 0 <= first < last:
                raise ValueError('invalid suffix scoring boundary')
            span = loss[index, first:last]
            per_document.append({'id': row['id'], 'tokens': len(span), 'nll': span.sum().item()})
    tokens = sum(row['tokens'] for row in per_document)
    return {'nll_per_suffix_token': sum(row['nll'] for row in per_document) / tokens,
            'tokens': tokens, 'documents': per_document}


def evaluate_target(registration: dict, target: dict, data: Path, serialized: Path,
                    runs: Path, output: Path, device) -> dict:
    settings = target['evaluation']
    corpus = registration['corpora'][target['corpus_id']]
    panel_root = data / target['corpus_id'] / settings['task_id']
    for name, checksum in settings['panel_files_sha256'].items():
        if file_hash(panel_root / name) != checksum:
            raise ValueError(f'frozen evaluation file changed: {name}')
    tokenizer_path = data / target['corpus_id'] / 'tokenizer.json'
    if file_hash(tokenizer_path) != corpus['tokenizer_sha256']:
        raise ValueError('evaluation tokenizer differs from the registered tokenizer')
    physics = settings['environment'] == 'ordinary-language'
    tokenizer = (PhysicsTokenizer if physics else SyntheticTokenizer)(
        tuple(json.loads(tokenizer_path.read_text())['vocabulary']))
    decoder = AuthoredCase.decode if settings.get('case_format') == 'authored-text-v1' else None
    panels = (load_panel(panel_root / 'labels-train.jsonl', physics=physics, decoder=decoder),
              load_panel(panel_root / 'validation.jsonl', physics=physics, decoder=decoder),
              load_reserved(panel_root, {name: settings['panel_files_sha256'][name]
                                          for name in ('items.jsonl', 'labels.jsonl')}, physics=physics, decoder=decoder))
    id_sets = [set(pane.ids) for pane in panels]
    if any(left & right for index, left in enumerate(id_sets) for right in id_sets[index + 1:]):
        raise ValueError('diagnosis fit, validation, and evaluation IDs must be disjoint')
    step = settings['checkpoint_step']
    rows = []
    if 'suffix_probe' in corpus:
        suffix_path = serialized / f'{target["corpus_id"]}-suffix-probe.jsonl'
        if file_hash(suffix_path) != corpus['suffix_probe']['sha256']:
            raise ValueError('registered suffix probe changed')
        rows = [json.loads(line) for line in suffix_path.read_text().splitlines()]
        if len(rows) != corpus['suffix_probe']['cases']:
            raise ValueError('registered suffix case count changed')
    blocks = []
    for seed in settings['seeds']:
        accuracy, suffix, attainment = {}, {}, {}
        starts = []
        for arm in corpus['mean_scores']:
            run = runs / f'{seed}-{arm}'
            checkpoint = run / f'checkpoint-{step:06d}.pt'
            starts.append(datetime.fromisoformat(json.loads((run / 'run.json').read_text())['training_started_at_utc']))
            model, state = _model(run, checkpoint, device)
            if state['step'] != step or state['emitted_tokens'] != settings['checkpoint_tokens']:
                raise ValueError('loaded checkpoint differs from registered exposure')
            features = tuple(frozen_features(model, panel, tokenizer, batch=settings['batch'], device=device)
                             for panel in panels)
            curve = label_curve(panels, features, budgets=tuple(settings['label_grid']), draws=tuple(settings['draws']),
                                penalties=tuple(settings['regularization_grid']), target=settings['target_accuracy'], raw=True)
            evidence = {'checkpoint_sha256': file_hash(checkpoint), 'curve': curve}
            if rows:
                probe = suffix_loss(model, rows, arm, tokenizer.vocabulary.index('<PAD>'), device)
                evidence['suffix_probe'] = probe
                suffix[arm] = probe['nll_per_suffix_token']
            write_json(output / f'{seed}-{arm}.json', evidence)
            accuracy[arm] = curve['mean_accuracy'][target['label_budget']]
            attainment[arm] = {'mean_capped_labels': mean(draw['capped_labels'] for draw in curve['draws']),
                               'fraction_attained': mean(draw['attained'] for draw in curve['draws'])}
        blocks.append({'block_id': str(seed), 'training_started_at_utc': min(starts).isoformat(),
                       'serialized_sha256': corpus['serialized_sha256'], 'accuracy': accuracy,
                       'suffix_nll': suffix, 'label_target': attainment})
    return {'target_id': target['target_id'], 'paired_blocks': blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True, help='run root with corpus ID and nominal scale subfolders')
    parser.add_argument('--data', type=Path, required=True, help='tokenizers and evaluation files grouped by corpus and task')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    registration = json.loads(args.registration.read_text())
    if digest({name: value for name, value in registration.items()
               if name != 'registration_sha256'}) != registration['registration_sha256']:
        parser.error('registration hash changed')
    torch.set_num_threads(1)
    audits = {}
    tasks = []
    for target in registration['predictions']:
        name, corpus_id, task_id = target['target_id'], target['corpus_id'], target['evaluation']['task_id']
        if any(not item or Path(item).name != item or item in {'.', '..'} for item in (name, corpus_id, task_id)):
            parser.error('target, corpus, and task IDs must be simple directory names')
        run_path = args.runs / corpus_id / str(int(target['scale']))
        audits[name] = audit_target(registration, target, run_path)
        tasks.append((target, run_path, args.output / name))
    args.output.mkdir()
    sources = ('challenge_evaluation.py', 'challenge.py', 'diagnosis.py', 'model.py')
    write_json(args.output / 'training-audit.json', {'schedules': audits,
                'registration_sha256': registration['registration_sha256'],
                'evaluator_implementation_sha256': {name: file_hash(Path(__file__).with_name(name)) for name in sources},
                'torch_version': str(torch.__version__)})
    observations = {'registration_sha256': registration['registration_sha256'], 'results': []}
    for target, run_path, destination in tasks:
        destination.mkdir()
        observations['results'].append(evaluate_target(registration, target, args.data, args.registration.parent, run_path, destination,
                                                       torch.device(args.device)))
    write_json(args.output / 'observed.json', observations)
    write_json(args.output / 'challenge-summary.json', score(registration, observations))
    if 'run_protocol' in registration:
        from .challenge_report import report
        write_json(args.output / 'challenge-report.json',
                   report(args.registration, args.output, args.runs, args.output))


if __name__ == '__main__':
    main()
