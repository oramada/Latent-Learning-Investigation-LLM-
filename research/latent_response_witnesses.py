"""Audit original-comment anchoring and search the full official preambles."""

from collections import Counter
from hashlib import sha256
from math import log
import re

from .corpus import write_json
from .latent_response_sources import ASSETS, OUT, RAW, read

STOP=set('a an and are as at be by for from has have in is it of on or that the their this to was were will with would proposal proposed comments rule usda ams' .split())


def terms(text):
    return [w for w in re.findall(r'[a-z0-9]+',text.lower()) if len(w)>2 and w not in STOP]


def evidence(query, blocks, limit=3):
    sets=[set(terms(text)) for _,text in blocks]
    df=Counter(term for block in sets for term in block)
    desired=set(terms(query))
    total=sum(log(2+len(sets)/(1+df[w])) for w in desired)
    if not blocks or not total:
        return []
    ranked=[(sum(log(2+len(sets)/(1+df[w])) for w in block&desired)/total,index)
            for (index,_),block in zip(blocks,sets,strict=True)]
    return [{'locator':idx,'query_term_overlap':round(score,5)} for score,idx in sorted(ranked,reverse=True)[:limit] if score>0]


def report():
    from .latent_docket_inventory import collect

    packet=read(RAW/'review_packet.json')
    sources=read(OUT/'sources.json')
    ids={x['document_id'] for x in packet}
    dockets=sorted(sources)
    comments={}
    for row in collect(ASSETS/'full','comments',['document_id','text','received_date','posted_date'],dockets):
        if row['document_id'] in ids and row['text']:
            comments[row['document_id']]=row
    records=[]
    local=[]
    judgments=read(OUT/'adjudication.json')
    for row in packet:
        doc=comments.get(row['document_id'])
        paragraphs=read(RAW/f'{row["final_fr"]}.preamble.json')
        preamble=[(r['paragraph'],r['text']) for r in paragraphs]
        final=evidence(row['text'],preamble)
        official_comment_url='https://www.regulations.gov/comment/'+row['document_id']
        digest=None
        original=[]
        if doc:
            text=doc['text']
            digest=sha256(text.encode()).hexdigest()
            words=text.split()
            blocks=[(i,' '.join(words[i:i+80])) for i in range(0,len(words),48)]
            original=evidence(row['text'],blocks)
        records.append({'audit_id':row['audit_id'],'comment_source_available':doc is not None,
                        'comment_url':official_comment_url,'comment_text_sha256':digest,'original_comment_search':original,
                        'official_paragraph_count_searched':len(preamble),'official_preamble_search':final})
        if judgments[row['audit_id']]['label']==0:
            local.append({'audit_id':row['audit_id'],'claim':row['text'],'reason':judgments[row['audit_id']]['reason'],
                          'candidates':[(m['locator'],dict(preamble)[m['locator']][:600]) for m in final]})
    write_json(OUT/'source_witnesses.json',records)
    write_json(RAW/'negative_review_sensitivity.json',local)


if __name__=='__main__':
    report()
