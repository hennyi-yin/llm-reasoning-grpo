from adherence import *
from trace import trace
exec(open('operand.py').read().split('for a,V in M.items():')[0]);F={}
for a,V in M.items():
 Y=[];d=outputs(a)
 for p in range(384):
  for k in ['00','01','10','11']:
   ns=list(map(int,re.findall(r'\d+',D[f'{p}-0-{k}']['question'])));u,v=ns[:2];b=[]
   for g in (0,1):
    pair=k[0]+str(1-int(k[1])) if g else str(1-int(k[0]))+k[1];ms=list(map(int,re.findall(r'\d+',D[f'{p}-{g}-{pair}']['question'])));x,=[x for x,y in zip(ns,ms) if x!=y];b.append(x)
   assert b[0]!=b[1];ok=all(ns.count(x)==1 and x>2 and x not in {u+v,u*v,u-v,u//v} for x in b)
   for g in (0,1):
    i=f'{p}-{g}-{k}';ops=trace(d[i],V[i][5]);t=2*(b[g] in ops)+(b[1-g] in ops);w=1-V[i][0];Y.append([ok]+[int(ok and t==j)*r for r in [1,w] for j in range(4)])
 F[a]=np.array(Y).reshape(16,-1,9);print(a,F[a].sum((0,1)))
for a,h in [('old','direct'),('archive_sft','base')]:
 if a not in F:continue
 z=(F[a]-F[h]).sum(1);idx=np.random.default_rng(2701).integers(16,size=(10000,16));w=z[idx].sum(1)/F[a].sum(1)[idx].sum(1)[:,0:1];print(a,np.round(np.quantile(w,[.025,.975],axis=0)*100,2));print(z[:,8].tolist())
