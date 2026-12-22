import csv,json,re,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'counts26.csv').open()))
assert len(rows)==17
assert sum(int(r['n'])*sum(bool(v) for v in list(r.values())[2:]) for r in rows)==24032
for f in ['report26.md','literature26.md']:
 for path in re.findall(r'\]\(([^)]+)\)',(P/f).read_text(encoding='utf-8-sig')):
  assert path.startswith('https://') or (P/path).is_file(),path
D={r['kind']:list(map(int,list(r.values())[2:])) for r in rows[:8]}
assert [a-b for a,b in zip(D['words'],D['count'])]==[7,46,5,36]
assert [a-b for a,b in zip(D['latewords'],D['latecount'])]==[24,43,14,38]
for f in ['cases26.json','follow26.json']:
 x=json.loads((P/f).read_bytes());print(f,len(x),hashlib.sha256((P/f).read_bytes()).hexdigest())
 print([r['question'] for r in x if r['source']=='train-5551' and r['kind'] in ['count','swapcount']])
print('OK')
