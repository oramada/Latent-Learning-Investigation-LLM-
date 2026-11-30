"""Audit a deterministic masked sample of docket source links against raw public records."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .corpus import file_hash,write_json
from .latent_docket_inventory import collect,day
from .lexicon import lexemes

ROOT=Path('results/latent-learning-program-v1/stage-6')
ASSETS=Path('artifacts/latent-learning-program-v1/dockets')


def take(rows,limit,tag):
    return sorted(rows,key=lambda row:sha256(f'masked provenance v1/{tag}/{row[0]}'.encode()).hexdigest())[:limit]


def phrase_recall(extracted,document):
    if not extracted or not document:
        return None
    words=lexemes(extracted)
    source=lexemes(document)
    width=min(4,len(words))
    if not width or not source:
        return None
    terms={words[i:i+width] for i in range(len(words)-width+1)}
    vocabulary={source[i:i+width] for i in range(len(source)-width+1)}
    return len(terms&vocabulary)/len(terms)


def report():
    file=ASSETS/'official_docket_features.json'
    rows=json.loads(file.read_text())
    official=json.loads((ROOT/'selector_protocol.json').read_text())
    if file_hash(file)!=official['input_sha256']:
        raise ValueError('Changed provenance source')
    cohort={d['docket_id']:d for d in rows}
    scope=sorted(cohort)
    root=ASSETS/'full'
    def load(table, key, fields):
        return {r[key]:r for r in collect(root,table,[key,*fields],scope)}
    finals=load('final_rules','document_id',['text','posted_date','federal_register_number'])
    proposals=load('proposals','document_id',['text','posted_date','federal_register_number'])
    units=load('provisions/final','unit_id',['document_id','obligation_text','section'])
    outcomes=defaultdict(list)
    for d in rows:
        for u in d['provisions']:
            if u['outcome']:
                label,link=u['outcome']
                outcomes[label].append((u['unit_id'],d['docket_id'],u,link))
    samples=[]
    for label,records in outcomes.items():
        for unit_id,docket,provision,final_id in take(records,8,label):
            d=cohort[docket]
            old=proposals[d['proposal']['document_id']]
            final=units[final_id]
            new=finals[final['document_id']]
            samples.append({'docket_id':docket,'proposed_unit_id':unit_id,'final_unit_id':final_id,
                'corpus_alignment':label,'proposed_fr':old['federal_register_number'],
                'final_fr':new['federal_register_number'],'proposal_section':provision['section'],
                'final_section':final['section'],'final_after_cutoff':day(new['posted_date'])>day(d['cutoff']),
                'proposal_raw_fourgram_recall':phrase_recall(provision['text'],old['text']),
                'final_raw_fourgram_recall':phrase_recall(final['obligation_text'],new['text'])})
    response=load('responses','response_key',['document_id','response_to_comment'])
    positives=[(key,d['docket_id'],rid) for d in rows for key,links in d['response_links'].items() for rid in links]
    response_sample=[]
    for key,docket,id in take(positives,12,'response'):
        r=response[id]
        rule=finals[r['document_id']]
        response_sample.append({'docket_id':docket,'claim_id':key,'response_key':id,'final_fr':rule['federal_register_number'],
            'final_after_cutoff':day(rule['posted_date'])>day(cohort[docket]['cutoff']),
            'response_paraphrase_raw_fourgram_recall':phrase_recall(r['response_to_comment'],rule['text'])})
    source_audit={'method':'Exact ID and cutoff checks, with fourgram coverage as a diagnostic for copied vs paraphrased text.',
                  'description':'Phrase overlap is retained as provenance evidence. It cannot adjudicate final change or whether the agency response addresses a given claim.',
                  'aligned_provisions':samples,'response_passages':response_sample}
    menu_path=ROOT/'menu_selections.json'
    claims_audit=[]
    if menu_path.exists():
        chosen=defaultdict(set)
        for menu in json.loads(menu_path.read_text()):
            if menu['method']=='coverage':
                chosen[menu['docket_id']].update(r['claim_id'] for r in menu['claims'])
        choices=defaultdict(list)
        for d in rows:
            for r in d['claims']:
                inclusion=r['claim_id'] in chosen[d['docket_id']]
                rare=r['cluster_size']==1
                choices[inclusion,rare].append((r['claim_id'],d['docket_id'],r))
        mask=[(key,docket,r) for tag,items in choices.items() for key,docket,r in take(items,6,str(tag))]
        stream=sorted(mask,key=lambda r:sha256(r[0].encode()).hexdigest())
        documents={r['document_id'] for _,_,r in mask}
        actual={r['document_id']:r for r in collect(root,'comments',
                ['document_id','text','posted_date','received_date','comment_on_document_id'],scope)
                if r['document_id'] in documents}
        for key,docket,r in stream:
            a=actual[r['document_id']]
            claims_audit.append({'claim_id':key,'docket_id':docket,'document_id':r['document_id'],
                'raw_text_fourgram_recall':phrase_recall(r['text'],a['text']),
                'both_dates_before_cutoff':max(day(a['posted_date']),day(a['received_date']))<=day(cohort[docket]['cutoff']),
                'parent_matches':a['comment_on_document_id']==cohort[docket]['proposal']['document_id']})
        source_audit.update(blind_mask_claims=claims_audit,
                            mask_key={key:{'selected_by_coverage':key in chosen[docket],
                                          'single_comment_cluster':r['cluster_size']==1}
                                      for key,docket,r in stream})
    write_json(ROOT/'source_provenance_audit.json',source_audit)


if __name__=='__main__':
    report()
