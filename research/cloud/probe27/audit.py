import json,hashlib,gzip,sys,numpy as np,re
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
Q=json.load(open('cases.json'));assert hashlib.sha256(Path('cases.json').read_bytes()).hexdigest()=='a8f773961996799c1c1ac3f99d56f51f938dcb571d2549836ba85de261bac964'
D={r['id']:r for r in Q};R=json.load(open('../mechanism24/dev22.json'));S=[r['id'] for r in R];A=['direct','old','base','archive_sft'];Z=['00','01','10','11','short','goal','plan'];K=['raw','care','goal','plan']
def audit(a,F):
 V={}
 for j in range(0,len(Q),120):
  z=json.load(gzip.open(f'data22/{a}-{j:03}.json.gz'));assert z['arm']==a;F.add(z['prompts'])
  for x,r in zip(z['rows'],Q[j:j+120],strict=True):
   i=x['id'];s=x['text'];g=to_decimal(r['gold']);assert i==r['id'];v=to_decimal(last_boxed(s));y=int(correctness_reward([s],[r['gold']])[0]);assert y==x['score']
   parsed=v is not None;end=s.strip().splitlines()[-1] if s.strip() else '';ns=re.findall(r'(?<![\d.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',end)
   if not parsed and x['stop']=='stop' and len(ns)==1 and '=' not in end:v=to_decimal(ns[0])
   V[i]=[y,int(parsed),int(x['stop']=='length'),x['n'],int(v==g),str(v.normalize()) if parsed else 'NA']
 assert len(V)==7376 and len(F)==1
 return V
if __name__=='__main__':
 F=set();M={}
 for a in sys.argv[1:] or A:
  V=M[a]=audit(a,F);print(a,'correct parsed clipped length relaxed')
  for ids in [[f'{p}-{g}-{k}' for p in range(384) for g in range(2)] for k in Z]+[[s+'-'+k for s in S] for k in K]:
   x=np.array([V[i][:5] for i in ids]);print(ids[0],*x[:,:3].sum(0),round(x[:,3].mean(),1),x[:,4].sum())
 print(F);json.dump(M,open(f'out{len(M)}.json','w'))
