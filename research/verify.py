"""Offline handoff audit. Requires Python 3.10+ and no credentials."""
import argparse
import csv
import gzip
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE / 'studies/mechanism'


def check(cond, message):
    if not cond:
        raise ValueError(message)


def manifest(name):
    rows = [line.split('  ', 1) for line in (HERE / name).read_text().splitlines()]
    result = {path: sha for sha, path in rows}
    check(len(result) == len(rows), name)
    return result


def summaries():
    def table(name):
        with (M / name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    official = table('official31.csv')
    subset = table('official34.csv')
    for arm, correct, limited in [('ablation',981,147), ('grpo',843,135), ('base',910,146), ('sft',787,123)]:
        for data, expected, n in [(official, correct, 1319), (subset, limited, 213)]:
            a = [r for r in data if r['arm'] == arm]
            check(len(a) == len({r['id'] for r in a}) == n, arm)
            check(sum(int(r['correct']) for r in a) == expected, arm)
    r33, r34 = table('scores33.csv'), table('scores34.csv')
    check(len(r33) == 10 and len(r34) == 96, 'source count')
    for arm, score, counts in [('direct',921,[156,177,576,284,230]), ('staged',584,[114,205,548,265,227]),
                               ('sft',578,[100,187,546,254,256]), ('base',915,[169,163,565,285,211])]:
        check(sum(int(r[arm]) for r in r33) == score, arm)
        rows = [r for r in r34 if r['arm'] == arm]
        check(len({r['train_id'] for r in rows}) == 24, arm)
        fields = ['first12','last12','combine24','max12','merge_answer24']
        check([sum(int(r[k]) for r in rows) for k in fields] == counts, arm)
    print('Verified official GSM8K, 213-item slice and rounds 33-34')


def unpack(stream, out, expected):
    with tarfile.open(fileobj=stream, mode='r|gz', bufsize=1024**2) as tar:
        for member in tar:
            path = Path(member.name)
            check(member.isfile() and not path.is_absolute() and '..' not in path.parts
                  and member.name in expected, member.name)
            data = tar.extractfile(member).read()
            check(hashlib.sha256(data).hexdigest() == expected.pop(member.name), member.name)
            dest = out / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(data)
    check(not expected, f'Missing {len(expected)} archive members')


def restore(src, out, weights):
    check(not out.exists(), 'Choose a new output directory')
    assets = manifest('assets.sha256')
    for name, sha in assets.items():
        if weights or name == 'evidence.tar.gz':
            check(hashlib.sha256((src / name).read_bytes()).hexdigest() == sha, name)
    out.mkdir(parents=True)
    with (src / 'evidence.tar.gz').open('rb') as f:
        unpack(f, out, manifest('evidence.sha256'))
    if weights:
        with tempfile.TemporaryFile() as f:
            for name in sorted(assets):
                if name.startswith('adapters.tar.gz.part'):
                    f.write((src / name).read_bytes())
            f.seek(0)
            unpack(f, out, manifest('adapters.sha256'))
    for folder, scores in [('rerun20',[989,826,844]), ('digits21',[985,829,0]), ('opening23b',[982,847,841])]:
        base = out / folder / 'evidence/goal/experiment'
        for arm, n in zip(['direct','old','goal'], scores):
            rows = json.loads((base / 'followup' / (arm+'.json')).read_bytes())
            check(len(rows) == 1319 and sum(r['correct'] for r in rows) == n, folder + arm)
        for line in (base / 'checksums').read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            if name.endswith('/active.lock') and sha == hashlib.sha256(b'').hexdigest():
                continue
            if not weights and name.endswith('.safetensors'):
                continue
            check(hashlib.sha256((base/name).read_bytes()).hexdigest() == sha, name)
    for n, expected in [(33,[921,584,578,915]),(34,[1193,1132,1087,1182])]:
        base = out / f'probe{n}'
        cases = json.loads((base / 'cases.json').read_bytes())
        prompts = set()
        for arm, count in zip(['direct','old','archive_sft','base'], expected):
            rows = []
            for k in range(0,1440,120):
                with gzip.open(base / f'data22/{arm}-{k:03d}.json.gz') as f:
                    data = json.load(f)
                check(data['arm']==arm, arm)
                prompts.add(data['prompts'])
                rows.extend(data['rows'])
            check([x['id'] for x in rows] == [x['id'] for x in cases], arm)
            check(sum(x['score'] for x in rows) == count, arm)
        check(len(prompts)==1, 'prompt mismatch')
    print('Verified archive members, training checksums, follow-up scores and raw shards')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore', nargs=2, type=Path, metavar=('DOWNLOADS','NEW_FOLDER'))
    parser.add_argument('--weights', action='store_true')
    args = parser.parse_args()
    summaries()
    if args.restore:
        restore(*args.restore, args.weights)
