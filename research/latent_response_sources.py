"""Freeze a probability sample and retrieve official final-rule audit records."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from .corpus import file_hash, write_json

PROGRAM=Path('results/latent-learning-program-v1/stage-6')
OUT=PROGRAM/'response-audit-v1'
ASSETS=Path('artifacts/latent-learning-program-v1/dockets')
RAW=ASSETS/'response-audit-v1'


def read(p):
    return json.loads(p.read_text())


def official(doc):
    with urlopen(f'https://www.federalregister.gov/api/v1/documents/{doc}.json',timeout=30) as stream:
        info=json.load(stream)
    if info['document_number']!=doc or info['type']!='Rule':
        raise ValueError(f'{doc}: wrong rule')
    with urlopen(info['full_text_xml_url'],timeout=30) as stream:
        source=stream.read()
    node=ET.fromstring(source)
    rule=node if node.tag=='RULE' else node.find('.//RULE')
    if rule is None:
        raise ValueError(f'{doc}: no rule element')
    paragraphs=[]
    for i,child in enumerate(rule):
        if child.tag=='REGTEXT':
            break
        for j, section in enumerate(child if child.tag=='SUPLINF' else (child,)):
            text=' '.join(' '.join(section.itertext()).split())
            if text:
                paragraphs.append({'paragraph':f'{i}.{j}','tag':section.tag,'text':text})
    if not paragraphs or not any(p['paragraph'].startswith('1.') or p['tag']=='SUPLINF' for p in paragraphs):
        raise ValueError(f'{doc}: unexpected preamble structure')
    (RAW/f'{doc}.xml').write_bytes(source)
    write_json(RAW/f'{doc}.preamble.json',paragraphs)
    return {'document_number':doc,'publication_date':info['publication_date'],'url':info['html_url'],
            'xml_url':info['full_text_xml_url'],'xml_sha256':sha256(source).hexdigest(),
            'preamble_sha256':file_hash(RAW/f'{doc}.preamble.json'),'paragraphs':len(paragraphs)}


def prepare():
    from .latent_docket_inventory import collect, day

    OUT.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    rows=read(ASSETS/'official_docket_features.json')
    folds=read(PROGRAM/'docket_splits.json')
    plan=OUT/'protocol.md'
    if not plan.exists():
        raise ValueError('Freeze the outcome and analysis before preparing records')
    dockets={row['docket_id']:row for row in rows}
    raw=list(collect(ASSETS/'full','final_rules',
                       ['document_id','document_subtype','federal_register_number','posted_date'],sorted(dockets)))
    refs={}
    for row in raw:
        key=row['docket_id']
        if row['document_subtype']=='Final Rule' and day(row['posted_date'])>day(dockets[key]['cutoff']):
            refs.setdefault(key,[]).append(row)
    if any(len(refs.get(key,[]))!=1 for key in dockets):
        raise ValueError('Require exactly one eligible final rule per docket')
    with ThreadPoolExecutor(max_workers=6) as worker:
        sources=list(worker.map(official,(refs[key][0]['federal_register_number'] for key in sorted(dockets))))
    manifest={}
    reports=[]
    sample=[]
    for key,source in zip(sorted(dockets),sources,strict=True):
        docket=dockets[key]
        if day(source['publication_date'])<=day(docket['cutoff']):
            raise ValueError('Official final rule predates the comment cutoff')
        claims=sorted(docket['claims'],key=lambda row:sha256(
            f'AMS-response-probability-sample/2026-11/v1/{row["claim_id"]}'.encode()).hexdigest())
        selected={}
        for item in claims:
            selected.setdefault(item['cluster_key'],item)
        selected=list(selected.values())[:6]
        fold=next(i for i,keys in enumerate(folds['folds']) if key in keys)
        manifest[key]=source|{'fold':fold,'final_document_id':refs[key][0]['document_id'],
                             'official_close':docket['cutoff'],'sample_count':len(selected)}
        for position,claim in enumerate(selected,1):
            ident=f'{key}/{position}'
            provenance={k:claim[k] for k in ('claim_id','document_id','cluster_key','posted','received')}
            sample.append({'audit_id':ident,'docket_id':key,**provenance})
            reports.append({'audit_id':ident,'docket_id':key,'final_fr':source['document_number'],
                            **provenance,'text':claim['text']})
    write_json(OUT/'sources.json',manifest)
    write_json(OUT/'sample_manifest.json',{'protocol_sha256':file_hash(plan),'rows':sample})
    write_json(RAW/'review_packet.json',reports)


if __name__=='__main__':
    prepare()
