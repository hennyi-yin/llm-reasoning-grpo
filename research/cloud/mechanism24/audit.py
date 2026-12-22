import json, gzip, sys, re, math, csv
from pathlib import Path
from collections import Counter
import numpy as np
from decimal import Decimal
root=Path('data22')
A=['base','archive_sft','direct','old']
seed=np.random.default_rng(42)
B=seed.integers(0,500,(10000,500))
def ci(d):
 d=np.array(d,dtype=float)*100
 return np.round([d.mean(),*np.quantile(d[B].mean(1),[.025,.975])],3).tolist()
def number(x):
 try:return Decimal(str(x).replace(',','').strip('$ '))
 except:return None
def solved(s,gold):
 if s[0]:return 1
 if s[3]!='stop' or s[4]!=None:return 0
 # Only unambiguous explicit final answers ending in a bare number.
 r=re.search(r'(?i)(?:\b(?:final )?answer\s*(?:is|:)|^|\n)\s*[*$ ]*([-+]?\d[\d,]*(?:\.\d+)?)[ .*$]*\Z',s[5].strip())
 return int(bool(r and number(r[1])==number(gold)))
choose=math.comb
def mixed(seq):return 1-sum(choose(n,8) for n in Counter(seq).values())/choose(32,8)
P={};F={};ids=[];fp=set();questions=[]
for arm in A:
 rows=[]
 for i in range(0,500,50):
  path=root/f'{arm}-{i:03}.json.gz'
  if not path.exists():break
  d=json.load(gzip.open(path));assert d['arm']==arm and len(d['rows'])==50
  fp.add(d['prompts']);rows.extend(d['rows'])
 if len(rows)<500:print(arm,'pending',len(rows));continue
 assert len(fp)==1
 ix=[(r['id'],r['gold'],r['question']) for r in rows];assert len(set(x[0] for x in ix))==500
 if not ids:ids=ix
 assert ids==ix
 raw=[];features=[]
 for r in rows:
  z=r['samples'];assert len(z)==32 and all(0<s[2]<=512 and s[3] in ('stop','length') for s in z)
  c=[s[0] for s in z];n=sum(c);raw.append(c)
  boxed=[number(s[4]) for s in z if s[4]!=None];v=Counter(boxed)
  mode=v.most_common(1)[0][0] if v else None
  wrong=Counter(k for k in boxed if k!=number(r['gold']))
  features.append(dict(p1=n/32,p8=1-choose(32-n,8)/choose(32,8),p32=int(n>0),all32=int(n==32),vote=int(mode==number(r['gold'])),mixed=mixed(c),reward_mixed=mixed([10*s[0]+s[1] for s in z]),cut=sum(s[3]=='length' for s in z)/32,valid=len(boxed)/32,relaxed=sum(solved(s,r['gold']) for s in z)/32,distinct=len(v),tokens=sum(s[2] for s in z)/32,wrong_majority=int(max(wrong.values(),default=0)>16),first_eq=sum('=' in s[5].strip().split('\n')[0] for s in z)/32))
 P[arm]=np.array(raw);F[arm]={k:np.array([f[k] for f in features]) for k in features[0]}
 print(arm,{k:round(float(v.mean()),5) for k,v in F[arm].items()})
