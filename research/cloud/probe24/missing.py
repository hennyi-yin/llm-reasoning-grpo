from pathlib import Path
import json,gzip,numpy as np,sys,hashlib,ast,operator,collections
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
from judge.src.followup_answers import final_candidate
Q=json.load(open('cases.json')); assert len(Q)==len(set(q['id'] for q in Q))==1440
G={r['id']:int(r['gold']) for r in Q}
def value(x):
 if isinstance(x,ast.Constant) and type(x.value)==int:return x.value
 op={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul}[type(x.op)];return op(value(x.left),value(x.right))
for r in Q:assert value(ast.parse(r['expr'],mode='eval').body)==int(r['gold'])
print('cases',len(Q),'unique',len(set(r['question'] for r in Q)))
P=Path('data22');Z={};F=set();arms=['base','archive_sft','direct','old'];kinds=['pair','single','expr'];out={}
B=np.random.default_rng(2401).integers(40,size=(10000,6,40))+np.arange(6)[None,:,None]*40
def ci(x):return np.round(100*np.r_[x.mean(),np.quantile(x[B].mean((1,2)),[.025,.975])],2)
for arm in ['base']:
 rows={}
 for j in range(0,1440,120):
  d=json.load(gzip.open(P/f'{arm}-{j:03}.json.gz'));assert d['arm']==arm;F.add(d['prompts'])
  for x,r in zip(d['rows'],Q[j:j+120],strict=True):
   assert x['id']==r['id'] and x['score']==int(correctness_reward([x['text']],[r['gold']])[0])
   v=to_decimal(last_boxed(x['text']));w=to_decimal(final_candidate(x['text'],numeric=True)[0]);oid=f"{r['p']}-{1-r['swap']}-{r['kind']}"
   if v==None:print(r["id"],repr(x["text"][-100:]))
   rows[x['id']]=(x['score'],int(w==G[x['id']]),v,int(v==G[oid]),int(x['stop']=='length'),x['n'])
 assert len(F)==1 and len(rows)==1440
 for kind in kinds:
  a,b=([rows[f'{i}-{j}-{kind}'] for i in range(240)] for j in range(2));u=a+b
  z=np.array([[x[0]*y[0],x[1]*y[1],(x[0]+y[0])/2,int(x[2]!=None and x[2]==y[2]),x[3]+y[3]] for x,y in zip(a,b)])
  Z[arm,kind]=z;print(arm,kind,'both relaxed single invariant opposite missing clip len',int(z[:,0].sum()),int(z[:,1].sum()),int(2*z[:,2].sum()),int(z[:,3].sum()),int(z[:,4].sum()),sum(x[2]==None for x in u),sum(x[4] for x in u),round(np.mean([x[5] for x in u]),1))
  out[arm+'_'+kind]=z.tolist()
