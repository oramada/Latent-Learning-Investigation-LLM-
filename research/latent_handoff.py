"""Build a read-only release of verified outputs with a file-level hash manifest."""

import argparse
import csv
from hashlib import sha256
from datetime import datetime,timezone
from io import StringIO
import json
from pathlib import Path
from posixpath import relpath
import re
import subprocess
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

from .corpus import file_hash

ROOT=Path('results/latent-learning-program-v1')
ASSETS=Path('artifacts/latent-learning-program-v1')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def csv_text(rows):
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def record(stage,analysis,endpoint,left,right,estimate,low,high,unit,n):
    return {'stage':stage,'analysis':analysis,'endpoint':endpoint,'method':left,'comparator':right,
            'estimate':estimate,'low_95':low,'high_95':high,'uncertainty_unit':unit,'sample_size':n}


def contrasts(stages):
    result=[]
    if 2 in stages:
        for r in read_csv(ROOT/'stage-2-final/diagnosis_contrasts.csv'):
            if r['fitting_groups']=='32' and r['treatment']=='faded' and r['comparator']=='input_graph':
                result.append(record(2,r['analysis'],f"{r['endpoint']} / {r['split']} / {r['wording']}",
                    r['treatment'],r['comparator'],r['difference'],r['low_95'],r['high_95'],'training seed',r['training_seeds']))
    path=ROOT/'stage-3/readout-confirmation/primary_contrasts.csv'
    if 3 in stages and path.exists():
        for r in read_csv(path):
            if r['budget_groups']!='32':
                continue
            role='confirmatory_primary' if (r['objective'],r['panel'],r['wording'],r['right'])==(
                      'diagnosis','primary','familiar','disrupted') else 'secondary'
            result.append(record(3,role,f"strict group accuracy / {r['objective']} / {r['panel']} / {r['wording']}",
                          r['left'],r['right'],r['estimate'],r['low_95'],r['high_95'],'training seed',r['seed_count']))
    scale=ROOT/'stage-3/replication-100m/readout/primary_contrasts.csv'
    if 3 in stages and scale.exists():
        for r in read_csv(scale):
            if r['budget_groups']=='32' and r['right']=='disrupted':
                role='registered cross-scale primary' if (r['objective'],r['wording'])==('diagnosis','familiar') else 'cross-scale secondary'
                result.append(record('3-100m',role,f"strict group accuracy / {r['objective']} / {r['wording']}",
                              r['left'],r['right'],r['estimate'],r['low_95'],r['high_95'],'training seed',r['seed_count']))
    if 4 in stages:
        for label in ('primary','replication','extension-v2'):
            for r in read_csv(ROOT/f'stage-4/{label}/primary_contrasts.csv'):
                if r['feedback_steps']!='0':
                    continue
                result.append(record(4,label,'first-trajectory success',*r['contrast'].split(' minus '),
                              r['estimate'],r['low_95'],r['high_95'],'independent maze',r['mazes']))
    if 5 in stages:
        for r in read_csv(ROOT/'stage-5/storage_contrasts.csv'):
            if r['analysis']=='primary':
                result.append(record(5,'primary',f"{r['endpoint']} / rescue",r['left'],r['right'],
                              r['estimate'],r['low_95'],r['high_95'],'training seed',r['seed_count']))
        for r in read_csv(ROOT/'stage-5/activation/intervention_contrasts.csv'):
            result.append(record(5,'replication','counterfactual switch rate',r['left'],r['right'],
                          r['estimate'],r['low_95'],r['high_95'],'eligible checkpoint',r['checkpoint_count']))
    path=ROOT/'stage-6/docket_contrasts.csv'
    if 6 in stages and path.exists():
        for r in read_csv(path):
            if r['analysis']=='feasibility_primary' or r['endpoint']=='response_positive_recall':
                result.append(record(6,r['analysis'],r['endpoint'],r['method'],r['comparator'],
                              r['estimate'],r['low_95'],r['high_95'],'docket component',r['docket_components']))
    response=ROOT/'stage-6/response-audit-v1/primary_contrasts.csv'
    if 6 in stages and response.exists():
        for r in read_csv(response):
            left,right=r['comparison'].split(' minus ')
            result.append(record('6-response',r['role'],'published-response Brier',left,right,
                          r['estimate'],r['low_95'],r['high_95'],'docket component',r['docket_components']))
    return result


def failures(stages):
    errors=[]
    for stage in stages:
        for file in sorted(ROOT.glob(f'stage-{stage}*/**/*ledger.json')):
            prefix=file.as_posix()
            payload=json.loads(file.read_text())
            if 'state' in payload:
                payload={'run':payload}
            for key,record in payload.items():
                if not isinstance(record,dict):
                    continue
                note=record.get('error',record.get('reason'))
                if not note and file.parent.name=='extension' and record.get('state')=='dispatched':
                    note='No reachable option under initial sampled forbidden region. Replaced by separately registered extension-v2.'
                if not note and file.name=='stale-deployment-ledger.json':
                    note='Execution rejected stale worker source. Replaced by pinned Modal app.'
                if note:
                    errors.append({'stage':stage,'ledger':prefix,'id':key,'status':record.get('state'),
                                   'call_id':record.get('call_id'),'reason':note})
    if 5 in stages:
        for r in read_csv(ROOT/'stage-5/activation/intervention_by_seed.csv'):
            if r['condition']=='changed' and r['eligible']!=r['candidate_cases']:
                errors.append({'stage':5,'ledger':'stage-5/activation/intervention_by_seed.csv','id':r['seed'],
                    'status':'ineligible cases','call_id':'',
                    'reason':f"{int(r['candidate_cases'])-int(r['eligible'])} natural prediction sets failed the preregistered gate."})
    if 6 in stages:
        path=ROOT/'stage-6/official_time_valid_joins.json'
        for r in json.loads(path.read_text())['dockets']:
            if r.get('exclusion'):
                errors.append({'stage':6,'ledger':path.as_posix(),'id':r['docket_id'],'status':'ineligible docket',
                                'call_id':'','reason':r['exclusion']})
    return errors or [{'stage':'','ledger':'','id':'','status':'','call_id':'','reason':'No recorded exclusions in this handoff.'}]


def source_files(stages):
    for path in sorted(ROOT.glob('*')):
        if path.is_file() and path.name not in ('release_manifest.json','run_summary.md'):
            yield path,Path('reproduction/design')/path.name
    for stage in stages:
        for path in sorted(ROOT.glob(f'stage-{stage}*/**/*')):
            if not path.is_file():
                continue
            relative=path.relative_to(ROOT)
            if path.suffix=='.pdf':
                destination=Path('figures')/relative
            elif 'predictions' in relative.parts or any(s in path.name for s in ('prediction','episode','trajector','batch-','menu_selections')):
                destination=Path('predictions')/relative
            elif 'splits' in relative.parts or any(s in path.name for s in ('split','cases.json','panel.jsonl','reveal_manifest')):
                destination=Path('splits')/relative
            elif path.suffix=='.csv':
                destination=Path('metrics')/relative
            else:
                destination=Path('reproduction')/relative
            yield path,destination
    if 2 in stages:
        for path in sorted((ASSETS/'panels').glob('*.jsonl')):
            if path.name.startswith('replication'):
                continue
            yield path,Path('splits/stage-2')/path.name
    if 3 in stages:
        for path in sorted((ASSETS/'exposure-panels-audited').glob('*')):
            yield path,Path('splits/stage-3')/path.name
    if 1 in stages:
        for path in sorted(Path('results/final-crossed-test-v1').rglob('*')):
            if path.is_file():
                yield path,Path('reproduction/pinned-execution')/path.relative_to('results/final-crossed-test-v1')
    for path in sorted(Path('research').glob('*.py')):
        yield path,Path('reproduction/code/research')/path.name


def formatted_document(path,destination,destinations):
    document=path.read_text()
    if path.name=='COMPUTE-ORDER.md' or not path.resolve().is_relative_to(ROOT.resolve()):
        return document

    def relocate(link):
        source=link[1]
        if source.startswith(('https:','http:','mailto:','#','/')):
            return link[0]
        name,marker,anchor=source.partition('#')
        target=destinations.get((path.parent/name).resolve())
        return ']('+relpath(target,destination.parent)+marker+anchor+')' if target else link[0]

    return re.sub(r'\]\(([^()\s]+)\)',relocate,document)


def pack(stages,output,summary):
    sources=list(source_files(stages))
    destinations={path.resolve():name for path,name in sources}
    documents={str(name):formatted_document(path,name,destinations) for path,name in sources if path.suffix=='.md'}

    manifest={'experiment_id':'latent-learning-program-v1','stages':stages,'created_at':datetime.now(timezone.utc).isoformat(),
              'repository_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'verbatim_order_sha256':file_hash(ROOT/'COMPUTE-ORDER.md'),
              'details':'Task-level protocols enumerate paired seeds, split hashes, trained checkpoint hashes, budgets and scoring.',
              'files':{str(name):{'sha256':file_hash(path),'bytes':path.stat().st_size} for path,name in sources}}
    text={'protocol.md':formatted_document(ROOT/'protocol.md',Path('protocol.md'),destinations),
          'run_summary.md':formatted_document(summary,Path('run_summary.md'),destinations),'metrics/primary_contrasts.csv':csv_text(contrasts(stages)),
          'metrics/exclusions_and_failures.csv':csv_text(failures(stages))}
    table=[]
    for path,name in sources:
        if any(fragment in path.name for fragment in ('by_seed','per_seed','per_maze','metrics_by_docket')):
            table.append({'file':name,'stage_folder':path.parent.name})
    text['metrics/per_seed_or_cluster.csv']=csv_text(table)
    for name,content in (documents|text).items():
        encoded=content.encode()
        manifest['files'][name]={'sha256':sha256(encoded).hexdigest(),'bytes':len(encoded)}
    text['manifest.json']=json.dumps(manifest,indent=2)+'\n'
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp')
    with ZipFile(temporary,'w',compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for path,name in sources:
            if str(name) not in documents:
                archive.write(path,name)
        for name,content in (documents|text).items():
            entry=ZipInfo(name)
            entry.external_attr=0o100444<<16
            archive.writestr(entry,content,compress_type=ZIP_DEFLATED)
    with ZipFile(temporary) as archive:
        if len(archive.namelist())!=len(set(archive.namelist())) or archive.testzip():
            raise ValueError('Handoff ZIP failed the integrity check')
    temporary.replace(output)
    output.chmod(0o444)
    if stages==list(range(8)):
        (ROOT/'release_manifest.json').write_text(text['manifest.json'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('summary',type=Path)
    p.add_argument('stages',type=int,nargs='+')
    args=p.parse_args()
    pack(args.stages,args.output,args.summary)
