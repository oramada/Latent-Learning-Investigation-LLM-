"""Audit time-valid whole-docket joins without assigning negatives to missing responses."""

import argparse
import json
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from .corpus import file_hash,write_json


TABLES=('proposals','final_rules','comments','comment_clusters','claims','responses','provisions/proposed',
        'provisions/final','links/proposed_to_final_provision','links/claim_to_proposed_provision',
        'links/response_to_comment')
AGENCIES=('ams','fsis')


def day(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def collect(root,table,columns,wanted):
    for agency in AGENCIES:
        for file in sorted((root/table/f'agency={agency}').glob('*.parquet')):
            yield from pq.read_table(file,columns=['docket_id',*columns],
                                     filters=[('docket_id','in',wanted)]).to_pylist()


def unique_by(rows, key):
    fields=defaultdict(list)
    for row in rows:
        if row[key]:
            fields[row[key]].append(row)
    return {k:values[0] for k,values in fields.items() if all(row==values[0] for row in values)}


def index(rows, key):
    result=defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def audit(root, output, audited_cutoffs=None):
    dockets=[r for r in pq.read_table(root/'dockets.parquet').to_pylist()
             if r['agency'] in AGENCIES and r['has_full_pipeline'] and r['n_proposals']==1
             and r['n_final_rules'] and day(r['proposals_comment_due_date'])]
    by_docket={r['docket_id']:r for r in dockets}
    if len(by_docket)!=len(dockets):
        raise ValueError('Ambiguous docket identifiers')
    ids=sorted(by_docket)
    def load(table, *columns):
        return list(collect(root,table,list(columns),ids))
    proposals=index(load('proposals','document_id','posted_date','comment_due_date','federal_register_number',
                          'document_subtype','related_rins','title','cfr','abstract'),'docket_id')
    finals=index(load('final_rules','document_id','posted_date','federal_register_number','document_subtype'),'docket_id')
    comments=index(load('comments','document_id','comment_on_document_id','posted_date','received_date','is_withdrawn'),
                   'docket_id')
    clusters=index(load('comment_clusters','document_id','is_representative','cluster_key','cluster_uid','cluster_size'),
                   'docket_id')
    claims=index(load('claims','document_id','claim_key','cluster_key','claim_text','is_cluster_representative'),
                 'docket_id')
    proposed=index(load('provisions/proposed','document_id','unit_id','obligation_text','section'),'docket_id')
    final_units=index(load('provisions/final','document_id','unit_id','section'),'docket_id')
    response_rows=index(load('responses','response_key','document_id','response_engagement_type'),'docket_id')
    ck=index(load('links/claim_to_proposed_provision','claim_key','unit_id','llm_label'),'docket_id')
    fk=index(load('links/proposed_to_final_provision','proposed_unit_id','final_unit_id','survival_status',
                  'docket_all_proposed_covered','docket_all_final_covered'),'docket_id')
    rk=index(load('links/response_to_comment','document_id','claim_key','response_key','match_scope'),'docket_id')
    rows=[]
    bundle=[]
    for name, docket in sorted(by_docket.items()):
        report={'docket_id':name,'agency':docket['agency'],'pipeline_comment_count':docket['n_comments']}
        rows.append(report)
        if len(proposals[name])!=1:
            report['exclusion']='proposal missing from scope or ambiguous'
            continue
        proposal=proposals[name][0]
        start=day(proposal['posted_date'])
        cutoff=day(proposal['comment_due_date'])
        if not start or not cutoff or start>=cutoff or cutoff!=day(docket['proposals_comment_due_date']):
            report['exclusion']='missing, inconsistent, or nonpositive cutoff interval'
            continue
        report.update(proposed_document_id=proposal['document_id'],proposed_fr=proposal['federal_register_number'],
                      proposal_type=proposal['document_subtype'],posted=start.isoformat(),provisional_cutoff=cutoff.isoformat())
        if audited_cutoffs is not None:
            authority=audited_cutoffs.get(name)
            if not authority or authority['status']!='verified':
                report['exclusion']='official cutoff unresolved'
                continue
            start=day(authority['proposal']['publication_date'])
            cutoff=day(authority['official_close'])
            report.update(official_cutoff=cutoff.isoformat(),cutoff_document=authority['official_close_source'])
        final_docs={r['document_id'] for r in finals[name] if r['document_subtype']=='Final Rule'
                    and day(r['posted_date']) and day(r['posted_date'])>cutoff}
        final_map={r['unit_id'] for r in final_units[name] if r['document_id'] in final_docs}
        eligible={}
        comment_counts=Counter()
        for c in comments[name]:
            received,posted=day(c['received_date']),day(c['posted_date'])
            if c['is_withdrawn'] is True:
                reason='withdrawn'
            elif not received or not posted:
                reason='missing date'
            elif c['comment_on_document_id']!=proposal['document_id']:
                reason='different or unknown parent'
            elif not start<=received<=cutoff or not start<=posted<=cutoff:
                reason='outside cutoff interval'
            else:
                reason='eligible'
                eligible[c['document_id']]=c
            comment_counts[reason]+=1
        members=defaultdict(set)
        for r in clusters[name]:
            members[r['cluster_key']].add(r['document_id'])
        clean={key for key,docs in members.items() if docs and docs.issubset(eligible)}
        representatives={r['cluster_key']:r for r in clusters[name] if r['is_representative']
                         and r['document_id'] in eligible and r['cluster_key'] in clean}
        inventory={r['claim_key']:r for r in claims[name] if r['document_id'] in eligible
                   and r['cluster_key'] in representatives and r['is_cluster_representative']
                   and r['document_id']==representatives[r['cluster_key']]['document_id'] and r['claim_text']}
        claim_links=defaultdict(set)
        for link in ck[name]:
            if link['llm_label']==1 and link['claim_key'] in inventory:
                claim_links[link['unit_id']].add(link['claim_key'])
        response={r['response_key'] for r in response_rows[name] if r['document_id'] in final_docs
                  and r['response_engagement_type']=='substantive_response'}
        response_claims=defaultdict(set)
        for link in rk[name]:
            claim=inventory.get(link['claim_key'])
            if claim and link['response_key'] in response and link['document_id'] in members[claim['cluster_key']]:
                response_claims[link['claim_key']].add(link['response_key'])
        outcome={}
        for key, options in index(fk[name],'proposed_unit_id').items():
            decisions={(row['survival_status'],row['final_unit_id']) for row in options}
            if len(decisions)==1:
                status, target=decisions.pop()
                if status in ('survived','modified') and target in final_map:
                    outcome[key]=(status,target)
        units=[{'unit_id':u['unit_id'],'section':u['section'],'text':u['obligation_text'],
                'claim_keys':sorted(claim_links[u['unit_id']]),'outcome':outcome.get(u['unit_id'])}
               for u in proposed[name] if u['document_id']==proposal['document_id'] and u['obligation_text']]
        report.update(comment_counts=dict(comment_counts), eligible_claims=len(inventory),
                      excluded_mixed_or_unknown_date_clusters=len(members)-len(clean),
                      verified_candidate_response_links=len(response_claims), aligned_units=len(outcome),
                      units_with_a_link=sum(bool(u['claim_keys']) for u in units),
                      eligible_final_documents=sorted(final_docs),
                      aligned_units_with_a_link=sum(bool(u['claim_keys'] and u['outcome']) for u in units))
        if not inventory or not units:
            report['exclusion']='no joined cutoff-valid claims or proposed provisions'
            continue
        bundle.append({'docket_id':name,'agency':docket['agency'],'cutoff':cutoff.isoformat(),'proposal':proposal,
            'claims':[{'claim_id':key,'document_id':r['document_id'],'cluster_key':r['cluster_key'],
                       'cluster_size':len(members[r['cluster_key']]),
                       'posted':str(eligible[r['document_id']]['posted_date']),
                       'received':str(eligible[r['document_id']]['received_date']),'text':r['claim_text']}
                      for key,r in sorted(inventory.items())],
            'provisions':units,'response_links':{k:sorted(v) for k,v in response_claims.items()}})
    for table in TABLES:
        if any(not (root/table/f'agency={agency}').is_dir() for agency in AGENCIES):
            raise ValueError(f'Missing scoped data table {table}')
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/('official_time_valid_joins.json' if audited_cutoffs else 'time_valid_join_inventory.json'),{'dockets':rows,'bundled_dockets':len(bundle),
        'input_sha256':{str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*.parquet'))},
        'agency_response_labels':'Machine-matched positive candidates. Unmatched claims remain unknown.',
        'change_labels':'Machine alignments between observed post-cutoff final units and specific proposed units. Ambiguous or missing alignments remain unknown.'})
    write_json(root.parent/('official_docket_features.json' if audited_cutoffs else 'gated_docket_features.json'),bundle)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--official-cutoffs',type=Path)
    args=parser.parse_args()
    official={r['docket_id']:r for r in json.loads(args.official_cutoffs.read_text())['rows']} if args.official_cutoffs else None
    audit(args.data,args.output,official)
