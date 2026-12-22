import json,gzip,hashlib,re,sys,numpy as np
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
from judge.src.followup_answers import final_candidate
from scan import R
S=[r['id'] for r in R];assert len(set(S))==500
A=['direct','old','base','archive_sft'];K='none words count code latewords latecount latecode repeat'.split()
def data(extra=False,arms=None):
 name,folder,h=('follow','follow','e5ef73e3c60b0eb5de7be55277b7efd7c376c11d72dee626fd4266e261b708af') if extra else ('cases','data22','9103949b140cab0ca862e999af45c1b139917b9daa0f2c75c0039b06db71d87a')
 b=Path(name+'.json').read_bytes();assert hashlib.sha256(b).hexdigest()==h
 Q=json.loads(b);assert len(Q)==len(set(r['id'] for r in Q));F=set();Z={}
 for a in arms or (A[:2] if extra else A):
  d={}
  for j in range(0,len(Q),120):
   z=json.load(gzip.open(Path(folder)/f'{a}-{j:03}.json.gz'));assert z['arm']==a;F.add(z['prompts'])
   for x,q in zip(z['rows'],Q[j:j+120],strict=True):
    i=S.index(q['source']);k=q['kind'];assert x['id']==q['id']==S[i]+'-'+k and str(R[i]['gold'])==q['gold']
    s=x['text'];v=to_decimal(last_boxed(s));g=to_decimal(q['gold']);w=to_decimal(final_candidate(s,numeric=True)[0]);y=int(correctness_reward([s],[q['gold']])[0]);assert y==x['score']
    n=q['decoy'];assert str(n) not in R[i]['question']+R[i]['answer'];prefix=s.split('\\boxed')[0];hit=bool(re.search(r'(?<![\d.])'+str(n)+r'(?!\d|\.\d)',prefix))
    d.setdefault(k,[None]*500)[i]=[y,int(w==g),int(v is None),int(x['stop']=='length'),int(hit),int(v==n),x['n'],str(v),hashlib.sha256(s.encode()).hexdigest()]
  for k,rows in d.items():assert sum(x is not None for x in rows)==(16 if k=='cut' else 500)
  Z[a]=d
 assert len(F)==1;print('hash',F);return Z
if __name__=='__main__':
 mode=sys.argv[1];Z=data(mode=='follow',A[:2] if mode=='partial' else None);json.dump(Z,open(mode+'.out','w'))
 for a,d in Z.items():
  print(a,'strict relaxed missing clip mention exact meanlen')
  for k,l in d.items():
   x=np.array([r[:7] for r in l if r]);print(k,*x.sum(0)[:6],round(x[:,6].mean(),1))
