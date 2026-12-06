"""Small artifact loader, integrity check and inventory for the final deliverable."""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Legacy identifiers keep the numerical code recognizable to the original team.
# Only storage changed; result payloads and feature order did not.
RECORDS = {
    'processed_data/dataset_config.json': 'data.configuration',
    'processed_data/feature_definitions.csv': 'data.feature_definitions',
    'baseline_results/results.json': 'baseline.results',
    'baseline_results/data_audit.json': 'baseline.data_audit',
    'experiment_results/selection.json': 'development.selection',
    **{f'final_results/{name}.json': f'classification.{name}' for name in
       ['protocol', 'protocol_seal', 'model_seal', 'fit', 'results', 'test_access']},
    **{f'final_results/{name}.csv': f'classification.{name}' for name in
       ['intervals', 'paired_intervals', 'subgroups', 'subgroup_intervals']},
    **{f'recommendation_results/{name}.json': f'recommendation.{name}' for name in
       ['protocol', 'replay_protocol', 'results', 'outcome_access']},
    **{f'recommendation_results/{name}.csv': f'recommendation.{name}' for name in
       ['summary', 'monthly', 'paired_intervals']},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    """Hash JSON payloads without depending on whitespace/key ordering."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


@lru_cache(maxsize=1)
def results():
    return json.loads((ROOT/'results/results.json').read_text(encoding='utf-8'))


def record(key):
    group, name = key.split('.')
    return results()[group][name]


def load_json(name):
    return record(RECORDS[name])


def load_table(name):
    """Restore original CSV strings through the same pandas CSV type inference."""
    import pandas as pd
    rows = record(RECORDS[name])
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    output.seek(0)
    return pd.read_csv(output)


def artifact(name):
    """Resolve trusted local checkpoints; never load backup weights silently."""
    return ROOT / {
        'baseline_results/logistic_regression.joblib': 'models/baseline.joblib',
        'final_results/models.joblib': 'models/final.joblib',
    }[name]


def manifest():
    return json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))


def verify(backup=False):
    info = manifest()
    for name, digest in info['files'].items():
        assert sha256(ROOT/name) == digest, name
    for key, source in info['records'].items():
        assert canonical(record(key)) == source['content_sha256'], key
    assert sha256(artifact('final_results/models.joblib')) == load_json('final_results/model_seal.json')['model_sha256']
    assert sha256(artifact('baseline_results/logistic_regression.joblib')) == info['files']['models/baseline.joblib']
    if (ROOT/'.git').exists():
        # Future ordinary commits/uploads are allowed; original published history
        # must remain an ancestor. Exact pre/post-cleanup refs are recorded separately.
        subprocess.check_call(['git', 'merge-base', '--is-ancestor', info['git']['head'], 'HEAD'], cwd=ROOT)
    for path in (ROOT/'notebooks').glob('*.ipynb'):
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        assert all(not c.get('outputs') and c.get('execution_count') is None
                   for c in cells if c['cell_type'] == 'code'), path
    checked = 0
    if backup:
        research = Path(os.environ.get('YELP_PROJECT_BACKUP', info['research_backup']['path']))
        snapshot = Path(os.environ.get('YELP_PROJECT_SNAPSHOT', str(research/Path(info['pre_cleanup_snapshot']['path']).name)))
        for entry, directory in [(info['research_backup'], research), (info['pre_cleanup_snapshot'], snapshot)]:
            assert sha256(directory/'manifest.json') == entry['manifest_sha256']
            inventory = json.loads((directory/'manifest.json').read_text(encoding='utf-8-sig'))
            for file in inventory['files']:
                assert sha256(directory/'repository'/file['path']) == file['sha256'], file['path']
                checked += 1
        for key, source in info['records'].items():
            original = snapshot/'repository'/source['original_path']
            assert sha256(original) == source['original_sha256'], key
            if original.suffix == '.csv':
                with original.open(encoding='utf-8', newline='') as stream:
                    value = list(csv.DictReader(stream))
            else:
                value = json.loads(original.read_text(encoding='utf-8'))
            assert canonical(value) == canonical(record(key)), key
        for name in ['models/baseline.joblib', 'models/final.joblib',
                     'notebooks/data_preparation.ipynb', 'notebooks/data_exploration.ipynb']:
            assert sha256(ROOT/name) == sha256(snapshot/'repository'/name), name
        for name in ['classification_protocol.md', 'recommendation_protocol.md']:
            original = (snapshot/'repository/docs'/name).read_text(encoding='utf-8')
            assert original in (ROOT/'docs/FROZEN_PROTOCOL.md').read_text(encoding='utf-8'), name
    print(json.dumps(dict(verified=True, files=len(info['files']), frozen_records=len(info['records']),
                         backup_files_checked=checked, no_fitting_or_test_replay=True), indent=2))


def inventory():
    files = [p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT).parts]
    git = [p for p in (ROOT/'.git').rglob('*') if p.is_file()]
    largest = max(files, key=lambda p: p.stat().st_size)
    print(json.dumps(dict(files=len(files), bytes=sum(p.stat().st_size for p in files),
                         git_files=len(git), git_bytes=sum(p.stat().st_size for p in git),
                         largest_file=largest.relative_to(ROOT).as_posix(),
                         largest_bytes=largest.stat().st_size), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'inventory', 'recipe'])
    parser.add_argument('--backup', action='store_true', help='Also verify both complete external backups and original payloads')
    args = parser.parse_args()
    if args.command == 'verify':
        verify(args.backup)
    elif args.command == 'inventory':
        inventory()
    else:
        plan = load_json('final_results/protocol.json')
        print(json.dumps({k: plan[k] for k in ['models', 'groups', 'fit_end', 'test_start', 'release_end', 'environment']}, indent=2))
