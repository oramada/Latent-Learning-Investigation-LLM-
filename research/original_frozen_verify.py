"""Independently replay original-device split, rendering, and saved logit commitments."""

from collections import Counter
import gzip
import json
from pathlib import Path

from .corpus import file_hash,write_json
from .lexicon import lexemes
from .original_frozen_preflight import ROOT,read
from .original_frozen_render import Template
from .second_round_data import graph_from_json,table_for,verify


def audit():
    target=ROOT/'panels'
    template=read(ROOT/'authors'/'templates.json')
    authors={name:Template(spec) for name,spec in template.items()}
    scope=read(target/'graph-lock.json')
    vocab=set(read(ROOT/'authors'/'tokenizer-preflight.json')['vocabulary'][3:])
    all_configs=set()
    counts={}
    for name,info in scope['allocated_pairs'].items():
        origin=target/info['file']
        assert file_hash(origin)==info['sha256']
        report=read(target/f'{name}-render-audit.json')
        path=target/report['data']['file']
        assert file_hash(path)==report['data']['sha256']
        split_counts=Counter()
        with path.open() as handle:
            pairs=list(map(json.loads,handle))
        assert len(pairs)==info['pairs']
        for pair in pairs:
            twins=pair['members']
            assert len(twins)==2
            left,right=map(graph_from_json,twins)
            assert left.leaves==right.leaves and left.rules==right.rules
            assert left.inputs[0][0]==right.inputs[0][0] and left.inputs[1]==right.inputs[1]
            assert left.inputs[0][1]!=right.inputs[0][1]
            assert twins[0]['expected']!=twins[1]['expected']
            assert twins[0]['foil']['expected']==twins[1]['foil']['expected']
            for m in twins:
                assert m['expected']==m['same_source_donor']['expected']
                for r in (m,m['foil'],m['same_source_donor']):
                    graph=graph_from_json(r)
                    assert graph.identifier==r['configuration_id'] and graph.identifier not in all_configs
                    assert verify(graph,'synthetic',table_for('synthetic'))==r['expected']
                    all_configs.add(graph.identifier)
                    for family,prompt in r['prompts'].items():
                        words=tuple(lexemes(prompt))
                        assert len(words)<384 and not set(words)-vocab
                        assert set(prompt.lower())<=set('abcdefghijklmnopqrstuvwxyz01234 .,:;=\t\r\n')
                        assert words[-3:]==('final','output',':')
                        if family!='familiar':
                            reconstructed,roles,end=authors[family].render(graph)
                            assert prompt==reconstructed
                            assert r['semantic_indices'][family]['roles']==roles
                            assert r['semantic_indices'][family]['connection_end']==end
                            assert r['semantic_indices'][family]['pre_answer']==len(words)
                        split_counts[family]+=1
        assert sum(split_counts.values())==len(pairs)*6*(len(report['families'])+1)
        counts[name]=dict(split_counts)
    final=ROOT/'confirmation'
    score=read(final/'score-ledger.json')
    lock=read(final/'protocol.json')
    assert set(score)==set(lock['checkpoints'])
    for name,digest in lock['worker_sources'].items():
        assert file_hash(Path('research')/name)==digest
    verified={}
    max_probability_difference=0.
    for key,identity in lock['checkpoints'].items():
        if '/25m/E/' in key:
            continue
        d=final/'logits'/key
        receipt=read(d/'receipt.json')
        assert receipt['checkpoint_sha256']==identity
        assert receipt['protocol_sha256']==file_hash(final/'protocol.json')
        assert receipt['source_sha256']==file_hash(Path('research/original_frozen_logit_export.py'))
        f=d/'logits.json.gz'
        assert file_hash(f)==receipt['sha256']
        with gzip.open(f,'rt') as handle:
            entries=json.load(handle)
        ref=final/'runs'/key/'predictions.jsonl'
        assert file_hash(ref)==score[key]['predictions']['sha256']
        assert len(entries)==receipt['rows']
        with ref.open() as handle:
            for raw, p in zip(entries,map(json.loads,handle),strict=True):
                assert all(raw[k]==p[k] for k in ('group','configuration_id','wording'))
                assert len(raw['logits'])==5 and len(raw['probabilities'])==5
                gap=max(abs(left-right) for left,right in zip(raw['probabilities'],p['scores'],strict=True))
                assert gap<=1e-6
                max_probability_difference=max(max_probability_difference,gap)
                winners=[i for i,score in enumerate(raw['probabilities']) if score==max(raw['probabilities'])]
                assert p['prediction']==(winners[0] if len(winners)==1 else None)
        verified[key]=len(entries)
    write_json(ROOT/'verification.json',{'all_distinct_graphs':len(all_configs),'renderer_counts':counts,
               'secondary_raw_logit_records':verified,'worker_sources_verified':lock['worker_sources'],
               'max_absolute_secondary_probability_difference':max_probability_difference,
               'secondary_decision_mismatches':0})


if __name__=='__main__':
    audit()
