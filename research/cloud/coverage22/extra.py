from cues import *
from judge.src.extract import to_decimal,last_boxed
def valid(r):return to_decimal(last_boxed(r['text']))!=None
for b in ['fixed8','fixed1']:
 f=Path('data22')/f'cue-old-{b}.meta'
 if not f.exists():continue
 rows=json.load(open(f));assert [r['id'] for r in rows]==ids
 assert all(len(r['tokens'])==int(b[-1]) and r['length']<=1024 for r in rows)
 assert len(set(r['prefix'] for r in rows))==1
 X['old',b]=rows;C['old',b]=np.array([r['correct'] for r in rows]);print('cue',b,repr(rows[0]['prefix']),'n',C['old',b].sum(),'length',np.mean([r['length'] for r in rows]),'fmt',sum(r['fmt'] for r in rows),'first eq',sum('=' in r['text'].strip().splitlines()[0] for r in rows),'cut',sum(r['finish']=='length' for r in rows))
 for k in [('old','none'),('direct','none')]:
  d=C['old',b]-C[k];print('vs',k,sum(d>0),sum(d<0),delta(d))
for a in arms:
 for b,c in [('base','archive_sft'),('archive_sft','none'),('base','none'),('fixed8','none'),('fixed1','none')]:
  if (a,b) not in X:continue
  u=np.array([valid(r) and valid(s) for r,s in zip(X[a,b],X[a,c])]);d=C[a,b]-C[a,c];v=u&V
  print('both readable',a,b,c,u.sum(),d[u].sum(),delta(d[u]),'neither digits',v.sum(),delta(d[v]))
with open('expanded.csv','w') as f:
 w=csv.writer(f);w.writerow(['id']+['-'.join(k) for k in C]);w.writerows([[r]+[c[i] for c in C.values()] for i,r in enumerate(ids)])
