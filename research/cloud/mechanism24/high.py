import json,gzip,numpy as np,re
from decimal import Decimal
from collections import Counter,defaultdict
from judge.src.rewards import correctness_reward
refs=json.load(open('dev22.json'))
def nums(s):return [Decimal(x.replace(',','')) for x in re.findall(r'(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)',s)]
Q=[];M=[]
for r in refs:
 q=set(nums(r['question']));Q.append(q);g=set(nums(str(r['gold'])))
 M.append(list(dict.fromkeys(n for s in re.findall(r'<<[^<>]+=([^<>]+)>>',r['answer']) for n in nums(s) if n>=10 and n not in q|g)))
I=[i for i in range(500) if len(M[i])>=2]
def features(i,t):
 z=list(dict.fromkeys(n for n in nums(t.split('\\boxed')[0]) if n>=10 and n not in Q[i]))
 s=set(z);a=M[i];w=set(M[I[(I.index(i)+1)%len(I)]])
 return [int(a[0] in s),int(set(a)<=s),int(set(a)<=set(z[:4])),int(w<=s),len(z)]
def ci(x):
 x=np.asarray(x);v=np.random.default_rng(24).integers(len(x),size=(10000,len(x)))
 return np.round(100*np.r_[x.mean(),np.quantile(x[v].mean(1),[.025,.975])],2)
print('eligible',len(I));Z={}
for arm in ['base','archive_sft','direct','old']:
 rows=sum([json.load(gzip.open(f'data22/{arm}-{j:03}.json.gz'))['rows'] for j in range(0,500,50)],[])
 vals=[];diff=[];placebo=[]
 for i in I:
  r=rows[i];assert r['id']==refs[i]['id'];b=defaultdict(list);v=[]
  for y,_,l,stop,ans,t in r['samples']:
   h=features(i,t);v.append(h+[y])
   if stop=='stop' and ans!=None:b[(l//32,h[4])].append([y,*h])
  vals.append(np.mean(v,axis=0));pairs=[(x,z) for group in b.values() for x in group if x[0] for z in group if not z[0]]
  if pairs:
   diff.append(np.mean([x[2]-z[2] for x,z in pairs]));placebo.append(np.mean([x[4]-z[4] for x,z in pairs]))
 Z[arm]=np.array(vals);print(arm,np.round(Z[arm].mean(0),3),len(diff),ci(diff),ci(placebo))
for a,b in [('base','archive_sft'),('direct','old')]:
 d=Z[a]-Z[b];print(a,'vs',b,[ci(d[:,j]).tolist() for j in (0,1,2,3,5)])
for arm in ['old','direct']:
 for cue in (['none','base','archive_sft','fixed8','fixed1'] if arm=='old' else ['none','base','archive_sft']):
  rows=json.load(open(f'data22/cue-{arm}-{cue}.meta'));assert all(r['id']==ref['id'] for r,ref in zip(rows,refs,strict=True))
  ys=correctness_reward([r['text'] for r in rows],[r['gold'] for r in refs]);Z[arm,cue]=np.array([features(i,rows[i]['text'])+[ys[i]] for i in I]);print(arm,cue,Z[arm,cue].sum(0))
  if cue!='none':
   d=Z[arm,cue]-Z[arm,'none'];print([ci(d[:,j]).tolist() for j in (0,1,5)])
