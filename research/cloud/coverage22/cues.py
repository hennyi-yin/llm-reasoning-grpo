import json, re, numpy as np, csv
from pathlib import Path
from collections import Counter
refs=json.load(open('dev22.json'));ids=[r['id'] for r in refs]
X={};C={};prefix={};srcs=['none','base','archive_sft'];arms=['direct','old']
for a in arms:
 for b in srcs:
  f=Path('data22')/f'cue-{a}-{b}.meta'
  if not f.exists():continue
  rows=json.load(open(f));assert [r['id'] for r in rows]==ids
  assert all(0<r['length']<=1024 and len(r['tokens'])<=(0 if b=='none' else 8) for r in rows)
  block=[r['tokens'] for r in rows]
  if b in prefix:assert prefix[b]==block
  prefix[b]=block;X[a,b]=rows;C[a,b]=np.array([r['correct'] for r in rows]);assert np.isin(C[a,b],[0,1]).all()
  print(a,b,'correct',C[a,b].sum(),'mean length',round(np.mean([r['length'] for r in rows]),2),'fmt',sum(r['fmt'] for r in rows),'cut',sum(r['finish']=='length' for r in rows),'short',sum(len(t)<8 for t in block),'digit',sum(bool(re.search(r'\d',r['prefix'])) for r in rows),'first_eq',sum('=' in r['text'].strip().split('\n')[0] for r in rows))
if len(X)<6:quit()
V=np.array([not any(re.search(r'\d',X['old',k][i]['prefix']) for k in srcs) for i in range(500)])
print('neither prefix has digit',V.sum())
def delta(d):
 B=np.random.default_rng(42).integers(0,len(d),(10000,len(d)))
 return np.round(np.r_[d.mean(),np.quantile(d[B].mean(1),[.025,.975])]*100,3).tolist()
for a in arms:
 for b,c in [('base','archive_sft'),('base','none'),('archive_sft','none')]:
  d=C[a,b]-C[a,c];print(a,b,c,sum(d>0),sum(d<0),delta(d),'no digits',delta(d[V]) if V.any() else None)
for b in srcs:print('route gap',b,delta(C['direct',b]-C['old',b]))
print('interaction',delta((C['old','base']-C['old','archive_sft'])-(C['direct','base']-C['direct','archive_sft'])))
with open('cue.csv','w') as f:
 w=csv.writer(f);w.writerow(['id']+['-'.join(k) for k in C]);w.writerows([[r]+[c[i] for c in C.values()] for i,r in enumerate(ids)])
