from decimal import Decimal
from adherence import *
Q={r['id']:r for r in json.load(open('follow.json'))};V=json.load(open('paired.json'));ix=sorted({int(k.split('-')[0]) for k in Q});W={}
for a,d in V.items():
 for k in ['raw','goal','plan']:
  Y=[]
  for i in ix:
   t=[]
   for e in (0,1):
    u,v=[f'{i}-{e}-{g}-{k}' for g in [0,1]];h=int(d[v][1]!='NA' and Decimal(d[v][1])==Decimal(Q[u]['gold']));t.append([d[v][0],h,1-d[v][0]-h])
   Y.append(t)
  W[a,k]=np.array(Y);print(a,k,W[a,k].sum((0,1)),'both wrong goal',W[a,k][:,:,1].prod(1).sum())
z=(W['old','raw']-W['direct','raw']).mean(1);idx=np.random.default_rng(2702).integers(32,size=(10000,32));print(np.quantile(z[idx].mean(1),[.025,.975],axis=0))
for i in ix:
 u,v=[f'{i}-0-{g}-raw' for g in [0,1]]
 if V['old'][v][1]!='NA' and Decimal(V['old'][v][1])==Decimal(Q[u]['gold']) and V['direct'][v][0]:print(i,Q[v]['question'],Q[v]['gold'],Q[u]['gold'])
