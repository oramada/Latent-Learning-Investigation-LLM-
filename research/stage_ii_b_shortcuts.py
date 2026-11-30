"""Fit a text-only lexical shortcut under the shared development label budget."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from .stage_ii_b_bank import STOP, digest
from .stage_ii_b_task_eval import frozen_readout, load_panel


WORDS = re.compile(r'\w+(?:[./-]\w+)*')
SENTENCES = re.compile(r'(?<=[.!?])\s+|\n+')
CONTROL = 'simple-input'


def tokens(text: str) -> list[str]:
    return [token for token in WORDS.findall(text.casefold()) if token not in STOP]


def input_features(context: str, question: str, options: list[str]) -> list[list[float]]:
    if len(options) != 3:
        raise ValueError('the development shortcut expects three candidate choices')
    candidates = [set(tokens(value)) for value in options]
    shared = set.intersection(*candidates)
    question_terms = set(tokens(question)) - shared
    clauses = [set(tokens(sentence)) - shared for sentence in SENTENCES.split(context)]
    corpus = Counter(word for sentence in clauses for word in sentence)
    question_places = [i for i, sentence in enumerate(clauses) if sentence & question_terms]
    question_words = (set().union(*(clauses[i] for i in question_places)) - question_terms) if question_places else set()
    normalized_width = max(1, len(clauses) - 1)
    features = []
    for option in candidates:
        own = option - shared
        places = [i for i, sentence in enumerate(clauses) if sentence & own]
        words_near_candidate = (set().union(*(clauses[i] for i in places)) - own) if places else set()
        nearest = min((abs(i - j) for i in places for j in question_places), default=len(clauses))
        bridge = (words_near_candidate & question_words) - question_terms - own
        features.append([
            len(own) / max(1, len(option)),
            sum(word in corpus for word in own) / max(1, len(own)),
            len(own & question_terms) / max(1, len(own)),
            len(places) / max(1, len(clauses)),
            max(places, default=0) / normalized_width,
            float(bool(places and question_places)),
            min(1., nearest / normalized_width),
            len(set(places) & set(question_places)) / max(1, len(question_places)),
            sum(1 / corpus[word] for word in sorted(bridge)) / max(1, len(clauses)),
        ])
    return features


def lexical_readout(rows: list[dict], labels_per_family: int, *, seed: int = 8221) -> dict:
    features = {}
    for row in rows:
        if row['kind'] == 'transfer':
            # The feature function receives the same public text as the learned readout.
            values = input_features(row['context'], row['question'], row['options'])
            features[row['id'], CONTROL] = [(i, torch.tensor(value)) for i, value in enumerate(values)]
    return frozen_readout(rows, features, labels_per_family, seed=seed, variants=(CONTROL,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', type=int, default=64)
    parser.add_argument('--fit-labels', type=int, default=32)
    args = parser.parse_args()
    if min(args.groups, args.fit_labels) < 1 or args.output.exists():
        parser.error('positive group and label counts and a new output path are required')
    rows, manifest = load_panel(args.panel, args.groups)
    report = {'scope': 'Development-only lexical word-overlap and proximity control with matched labels and splits',
              'code_sha256': digest(Path(__file__)), 'panel_sha256': manifest['sha256'],
              'groups_limit_per_family': args.groups, 'frozen_readout': lexical_readout(rows, args.fit_labels)}
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
