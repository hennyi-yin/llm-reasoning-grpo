"""Audit development trajectories from the published checkpoint CSVs."""
import csv, json, hashlib, sys
from pathlib import Path
from collections import Counter
from decimal import Decimal
import numpy as np
root=Path(__file__).resolve().parents[2]/'repo'
sys.path.insert(0,str(root))
from src.extract import to_decimal
dev=root/'results'/'dev'
data={}
for arm,steps in [('sft',[436]),('grpo',range(50,601,50)),('grpo_no_sft',range(50,601,50))]:
 for step in steps:
  with (dev/arm/f'checkpoint-{step}.csv').open() as f: rows=list(csv.DictReader(f))
  assert len(rows)==500 and len(set(r['id'] for r in rows))==500
  assert all(r['task']=='gsm8k' and r['split']=='dev' and r['correct'] in ('True','False') for r in rows)
  ix=[(r['id'],r['question_sha256'],r['protocol_sha256']) for r in rows]
  if not data: ref=ix
  assert ref==ix
  data[arm,step]=rows
ids=[r[0] for r in ref]
print('ID SHA256',hashlib.sha256(','.join(ids).encode()).hexdigest())
c=np.array([[int(r['correct']=='True') for r in col] for col in data.values()])
ans=np.array([[to_decimal(r['extracted_answer']) for r in col] for col in data.values()])
s=c[0];a=c[1:13];b=c[13:]
print('scores',c.sum(1))
rng=np.random.default_rng(42);B=rng.integers(0,500,(10000,500))
def ci(d):
 return np.round(100*np.r_[d.mean(),np.quantile(d[B].mean(1),[.025,.975])],2)
for step in [0,7,11]:
 print('pair at',50*(step+1),ci(b[step]-a[step]))
print('gap change',ci((b[-1]-a[-1])-(b[0]-a[0])))
for label,mask in [('sft wrong',s==0),('sft right',s==1),('never',a.sum(0)==0),('always',a.sum(0)==12),('flip',(a.sum(0)>0)&(a.sum(0)<12))]:
 print(label,mask.sum(),'n at selected',a[-1,mask].sum(),b[7,mask].sum(),'all steps delta',np.round((b-a)[:,mask].sum(1).mean(),2))
for group,mat,pred in [('staged',a,ans[1:13]),('direct',b,ans[13:])]:
 allwrong=mat.sum(0)==0
 print(group,allwrong.sum(),'always same numeric wrong',sum(len(set(r))==1 and None not in r for r in pred[:,allwrong].T))
locked=(s==0)&(a.sum(0)==0)
same=locked&np.all(ans[1:13]==ans[0],axis=0)&(ans[0]!=None)
print('sft wrong through all',locked.sum(),'identical',same.sum(),'direct@400',b[7,locked].sum(),b[7,same].sum())
print('lost/gained',((a[-1]==0)&(b[7]==1)).sum(),((a[-1]==1)&(b[7]==0)).sum())
with Path(__file__).with_name('trajectory.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['id','sft','staged_hits','direct_hits','staged600','direct400','same_wrong'])
 for i,key in enumerate(ids):w.writerow([key,s[i],a[:,i].sum(),b[:,i].sum(),a[-1,i],b[7,i],int(same[i])])
print('same',np.flatnonzero(same).tolist())
print('locked',np.flatnonzero(locked).tolist())
