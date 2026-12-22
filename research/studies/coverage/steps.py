"""Retrospective check on published GSM8K test predictions, no regeneration."""
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import csv,hashlib
f=Path.home()/'.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet'
rows=pq.read_table(f).to_pylist()
assert len(rows)==1319
print('parquet',hashlib.sha256(f.read_bytes()).hexdigest())
data={}
with (Path(__file__).resolve().parents[2]/'repo/results/per_problem.csv').open() as fh:
 for r in csv.DictReader(fh):
  if r['task']!='gsm8k':continue
  i=int(r['id'].split('-')[1])
  assert r['split']=='test' and r['question_sha256']==hashlib.sha256(rows[i]['question'].encode()).hexdigest()
  assert (i,r['model']) not in data and r['correct'] in ('True','False')
  data[i,r['model']]=r
X=np.array([[int(data[i,m]['correct']=='True') for i in range(1319)] for m in ('base','sft','ablation','grpo')])
step=np.array([r['answer'].count('<<') for r in rows]);g=[step<=2,step==3,step>=4]
rng=np.random.default_rng(42)
def score(x):
 return np.round(100*np.r_[x.mean(),np.quantile(x,[.025,.975])],3)
print(X.sum(1))
for d in [X[0]-X[1],X[2]-X[3]]:
 arr=[]
 for u in g:
  h=d[u];v=h[rng.integers(0,len(h),(10000,len(h)))].mean(1)
  arr.append(v);print('n',u.sum(),'scores',X[:,u].sum(1),'net',h.sum(),'delta and ci',round(h.mean()*100,3),score(v)[1:])
 print('long minus short',round(100*(d[g[-1]].mean()-d[g[0]].mean()),3),score(arr[-1]-arr[0])[1:])
