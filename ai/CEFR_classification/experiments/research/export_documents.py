"""Create local document development inputs for the existing M5c/M6 scripts."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from research.datasets.frozen import LOCK_PATH, load_frozen_partition
from research.replay import source_client


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    lock = json.loads(LOCK_PATH.read_text(encoding='utf-8-sig'))
    with TemporaryDirectory() as tmp:
        membership = Path(source_client().download_artifacts(lock['selected_run_id'], lock['manifest_artifact'], tmp))
        groups = {}
        for name, count in [('train', 471), ('validation', 157)]:
            records, families = load_frozen_partition(args.raw_dir, membership, name)
            rows = [{'record_id': r.record_id, 'family_id': families[r.record_id], 'text': r.text, 'cefr_level': r.cefr_level, 'granularity': r.granularity} for r in sorted(records, key=lambda x:x.record_id) if r.granularity == 'document']
            if len(rows) != count: raise RuntimeError('Unexpected document count')
            groups[name] = rows
        if {r['family_id'] for r in groups['train']} & {r['family_id'] for r in groups['validation']}:
            raise RuntimeError('Family leakage')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'test_included': False, 'granularity': 'document', 'partition_run_id': lock['selected_run_id'], 'partition_manifest_sha256': lock['manifest_sha256'], 'files': {}}
    for name, rows in groups.items():
        path = args.output / f'{name}.jsonl'
        path.write_bytes(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n' for row in rows).encode('utf-8'))
        manifest['files'][name] = {'filename':path.name,'sha256':sha256(path.read_bytes()).hexdigest(),'records':len(rows),'class_distribution':dict(Counter(r['cefr_level'] for r in rows))}
    (args.output/'document_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Local development document export complete. Keep it private; no reserved test rows exported.')


if __name__ == '__main__':
    main()
