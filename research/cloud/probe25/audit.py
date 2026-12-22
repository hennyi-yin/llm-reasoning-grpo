import json,gzip,hashlib,re,sys,numpy as np
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
from judge.src.followup_answers import final_candidate
Q=json.load(open('cases.json'));assert len(Q)==len({q['id'] for q in Q})==5400
assert hashlib.sha256(Path('cases.json').read_bytes()).hexdigest()=='b813969ab5a828339c8c49ade51b87138246b209aab0abcf5aa11965de26fa07'
C=json.load(open('corrected.json'))
assert hashlib.sha256(Path('corrected.json').read_bytes()).hexdigest()=='aed1717e2cfbdf3e7f2ceff646e69a361171ed2619a1267c869e5bc7e5744b4a'
for r,c in zip(Q,C,strict=True):assert dict(r,gold=str(r['mid']))==c if r['kind']=='sub' else r==c
K='none neutral role expr result both named sub math'.split();A=sys.argv[1:] or ['direct','old','base','archive_sft']
F=set();D={};P=Path('data22')
for arm in A:
 V={k:np.full((600,6),-1,dtype=int) for k in K}
 for j in range(0,5400,120):
  d=json.load(gzip.open(P/f'{arm}-{j:03}.json.gz'));assert d['arm']==arm;F.add(d['prompts'])
  for x,q in zip(d['rows'],Q[j:j+120],strict=True):
   s=x['text'];g=int(q['gold']);k=q['kind'];p=q['p'];assert q['family']==p//30 and x['id']==q['id']==f'{p}-{k}'
   y=int(correctness_reward([s],[q['gold']])[0]);assert y==x['score']
   if k=='sub':
    g=q['mid'];y=int(correctness_reward([s],[str(g)])[0])
   nums=[float(z.replace(',','')) for z in re.findall(r'(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',s.split('\\boxed')[0])]
   v=to_decimal(last_boxed(s));w=to_decimal(final_candidate(s,numeric=True)[0]);V[k][p]=[y,w==g,v is None,x['stop']=='length',q['mid'] in nums,x['n']]
 assert len(F)==1 and all((v>=0).all() for v in V.values());D[arm]=V
 print(arm,'strict/relaxed/missing/clip/mid/mean length')
 for k,v in V.items():print(k,*v[:,:5].sum(0),round(v[:,5].mean(),1))
print('prompt',F);json.dump({a:{k:v.tolist() for k,v in u.items()} for a,u in D.items()},open('results-'+str(len(A))+'.json','w'))
