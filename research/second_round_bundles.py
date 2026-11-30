"""Build local candidate training and inference bundles for a later protocol lock."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile

from .corpus import canonical_json, file_hash, write_json
from .second_round_data import TEXT_LAWS, TEXT_RULES


TRAIN_KEYS = ('train','primitives')
EVALUATION_KEYS = ('primitives','fit_diagnosis','validation_diagnosis',
                   'confirmation_rewiring','confirmation_diagnosis','deeper')


def verified(path, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest()!=expected:
        raise ValueError(f'input changed: {path}')
    return payload


def write_archive(location, payloads):
    with tempfile.NamedTemporaryFile(dir=location.parent,delete=False) as temporary:
        tmp = Path(temporary.name)
        try:
            with gzip.GzipFile(fileobj=temporary,filename='',mode='wb',mtime=0) as stream:
                with tarfile.open(fileobj=stream,mode='w') as archive:
                    for name,data in sorted(payloads.items()):
                        if Path(name).name!=name:
                            raise ValueError('benchmark archives use a flat file whitelist')
                        entry = tarfile.TarInfo(name)
                        entry.size = len(data)
                        archive.addfile(entry,BytesIO(data))
            temporary.flush()
            tmp.replace(location)
        finally:
            tmp.unlink(missing_ok=True)


def candidate(source, depth_manifest, depth_input, destination, *, expanded_training=None):
    base_file = source/'manifest.json'
    base_sha = file_hash(base_file)
    base = json.loads(base_file.read_bytes())
    depth = json.loads(depth_manifest.read_bytes())
    if depth['base_manifest_sha256']!=base_sha or depth['environment']!=base['environment']:
        raise ValueError('sealed depth panel was built for another benchmark')
    records = {**base['records'],**depth['records']}
    expansion = None
    if expanded_training is not None:
        expansion = json.loads((expanded_training/'manifest.json').read_text())
        if (base['environment']!='synthetic' or expansion['base_manifest_sha256']!=base_sha or
                expansion['records']['primitives']!=records['primitives'] or
                set(expansion['records'])!=set(TRAIN_KEYS)):
            raise ValueError('expanded training does not share the locked synthetic split and primitive entries')
    destination.mkdir(parents=True,exist_ok=True)
    output = {'phase':'candidate bundles only; confirmation protocol has not been locked',
              'environment':base['environment'],'base_manifest_sha256':base_sha,
              'depth_manifest_sha256':file_hash(depth_manifest),'archives':{}}
    for phase,keys in (('training',TRAIN_KEYS),('evaluation',EVALUATION_KEYS)):
        manifest = {**base,'records':{name:dict(records[name]) for name in keys},
                    'base_manifest_sha256':base_sha,'bundle_phase':phase}
        archive = {}
        if phase=='training' and expansion is not None:
            manifest.update(records=expansion['records'],train_devices=expansion['train_devices'],
                            expanded_training_configurations_sha256=expansion['expanded_training_configurations_sha256'])
        for key in keys:
            entry = manifest['records'][key]
            source_dir = (depth_input if key=='deeper' else
                          expanded_training if key=='train' and expansion is not None else source)
            archive[entry['file']] = verified(source_dir/entry['file'],entry['sha256'])
        if phase=='training' and base['environment']=='authored-text':
            record = manifest['records']['primitives']
            base_rows = [json.loads(line) for line in archive[record['file']].splitlines()]
            enriched = [{**row,'lookup_prompt':f'Rule {TEXT_RULES[row["rule"]]}: {TEXT_LAWS[row["rule"]]}. {row["lookup_prompt"]}'}
                        for row in base_rows]
            payload = ''.join(canonical_json(row)+'\n' for row in base_rows+enriched).encode()
            archive[record['file']] = payload
            record.update(rows=len(base_rows)+len(enriched),sha256=sha256(payload).hexdigest())
            manifest['shared_laws'] = dict(zip(TEXT_RULES,TEXT_LAWS,strict=True))
        archive['manifest.json'] = (json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
        filename = destination/f'{phase}.tar.gz'
        write_archive(filename,archive)
        output['archives'][phase] = {'file':filename.name,'sha256':file_hash(filename),
            'manifest_sha256':sha256(archive['manifest.json']).hexdigest(),'included_records':list(keys)}
    write_json(destination/'bundle-audit.json',output)
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('depth_manifest',type=Path)
    parser.add_argument('depth_inputs',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--expanded-training',type=Path)
    args = parser.parse_args()
    candidate(args.source,args.depth_manifest,args.depth_inputs,args.destination,expanded_training=args.expanded_training)
