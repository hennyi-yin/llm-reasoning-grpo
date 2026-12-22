from adherence import *
from decimal import Decimal
M=json.load(open('out4.json'));L={}
def early(s,g):
 s=s.split('\\boxed')[0].replace(',','');t=re.findall(r'=\s*\$?\s*(-?\d+(?:\.\d+)?)(?![\d/])',s);return int(any(Decimal(x)==to_decimal(g) for x in t[:-1]))
for a,V in M.items():
 d=outputs(a);Y=[]
 for x in S:
  i=x+'-raw';g=D[i]['gold'];w=1-V[i][0];h=early(d[i],g);num=re.findall(r'\d+(?:\.\d+)?',D[i]['question'].replace(',',''));Y.append([w,w*h,w*h*int(to_decimal(g)>2 and to_decimal(g) not in map(Decimal,num)),int(to_decimal(g)>2 and to_decimal(g) not in map(Decimal,num))])
 L[a]=np.array(Y);print(a,L[a].sum(0));print('ids',np.where(L[a][:,1])[0].tolist())
for a,b in [('old','direct'),('archive_sft','base')]:
 print(a,ci(L[a][:,1]-L[b][:,1]),ci(L[a][:,2]-L[b][:,2]))
q={r['id']:r for r in json.load(open('follow.json'))};V=json.load(open('paired.json'));ix=sorted({int(k.split('-')[0]) for k in q});B={}
for a in V:
 d=outputs(a,'follow');Y=[]
 for j in ix:
  t=[]
  for e in (0,1):
   u,i=[f'{j}-{e}-{g}-raw' for g in [0,1]];z=early(d[i],q[i]['gold']);o=V[a][i][1]!='NA' and Decimal(V[a][i][1])==Decimal(q[u]['gold']);t.append([z*(1-V[a][i][0]),z*int(o)])
  Y.append(t)
 B[a]=np.array(Y);print(a,B[a].sum(0))
idx=np.random.default_rng(2702).integers(32,size=(10000,32));print(np.quantile((B['old']-B['direct']).mean(1)[idx].mean(1),[.025,.975],axis=0))
