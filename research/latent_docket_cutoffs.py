"""Check proposal and extension dates against Federal Register records."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen

from .corpus import write_json

ROOT=Path('results/latent-learning-program-v1/stage-6')
API='https://www.federalregister.gov/api/v1/documents'
FIELDS=('document_number','title','publication_date','comments_close_on','dates','docket_ids',
        'regulation_id_numbers','type','html_url')
EXTENSION=re.compile(r'extend|expan|reopen|re-open|correct|withdraw|comment period',re.I)


def records(resource, fields=(), **query):
    args=[*query.items(),*(('fields[]',f) for f in fields)]
    with urlopen(API+resource+'?'+urlencode(args),timeout=25) as caller:
        return json.load(caller)


def verify(row):
    docket,doc=row['docket_id'],row['proposed_fr']
    out={'docket_id':docket,'proposed_fr':doc,'corpus_cutoff':row['provisional_cutoff']}
    try:
        proposal=records(f'/{doc}.json',FIELDS)
        related=records('.json',FIELDS,**{'conditions[docket_id]':docket,'per_page':100})
        out.update(proposal=proposal,related_document_count=related['count'])
        if related['count']>100:
            return out|{'status':'unknown: related records exceed audit scope'}
        if (doc not in {r['document_number'] for r in related['results']} or
                proposal['type']!='Proposed Rule' or not proposal.get('comments_close_on')):
            return out|{'status':'unknown: official proposal, docket, or cutoff missing'}
        dates=[(proposal['comments_close_on'],doc)]
        siblings=[]
        for other in related['results']:
            if other['document_number']==doc or other['publication_date']<=proposal['publication_date']:
                continue
            if other['type']=='Rule':
                continue
            if EXTENSION.search(other['title'] or '') or other.get('comments_close_on'):
                siblings.append(other)
                if other.get('comments_close_on') and re.search(r'extend|reopen|re-open',other['title'] or '',re.I):
                    dates.append((other['comments_close_on'],other['document_number']))
        out['deadline_candidates']=siblings
        if any(r['document_number'] not in {candidate for _,candidate in dates} for r in siblings):
            return out|{'status':'unknown: later notice needs manual deadline interpretation'}
        close,authority=max(dates)
        if date.fromisoformat(close)<=date.fromisoformat(proposal['publication_date']):
            return out|{'status':'unknown: inconsistent official dates'}
        return out|{'status':'verified','official_close':close,'official_close_source':authority,
                    'corpus_matches_official_close':close==row['provisional_cutoff']}
    except (ValueError, OSError, KeyError) as error:
        return out|{'status':f'unknown: source fetch or schema error ({type(error).__name__})'}


def audit():
    data=json.loads((ROOT/'time_valid_join_inventory.json').read_text())
    eligible=[row for row in data['dockets'] if row.get('proposed_fr') and row.get('aligned_units_with_a_link')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(verify,eligible))
    write_json(ROOT/'official_cutoff_audit.json',{'source':'https://www.federalregister.gov/developers/documentation/api/v1',
                   'rows':result,'verified':sum(r['status']=='verified' for r in result)})


if __name__=='__main__':
    audit()
