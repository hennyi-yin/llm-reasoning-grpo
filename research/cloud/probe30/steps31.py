from common import *
from decimal import Decimal as F
from collections import Counter
R=json.load(open('trace.json'));dev={r['id']+'-none':r for r in json.load(open('../mechanism24/dev22.json'))}
def norm(s):return re.sub(r'(?<=\d),(?=\d)','',s).replace('−','-')
def nums(s):return [F(n) for n in re.findall(r'(?<![.\d])\d+(?:\.\d+)?(?!\d|\.\d)',norm(s))]
pat=r'(?<![.\d])\d+(?:\.\d+)?(?!\d|\.\d)'
D,S,T=[{x[2]:x for x in R if x[:2]==[26,a]} for a in A[:3]]
for U,V in [(D,S),(S,D),(D,T),(T,D)]:
 c=Counter();ex={}
 for i,r in dev.items():
  if not U[i][4] or V[i][4]:continue
  q=nums(r['question']);g=F(V[i][3]);m=list(dict.fromkeys(z for b in re.findall(r'<<[^<>]+=([^<>]+)>>',r['answer']) for z in nums(b) if z>=2 and z not in q+[g]));u,v=[set(nums(h[i][-1].split('\\boxed')[0])) for h in [U,V]]
  key='hit' if V[i][5] else 'empty' if not m else 'first' if m[0] not in v else 'later' if set(m)-v else 'all'
  c[key]+=1;c[key+'+']+=int(set(m)<=u);ex.setdefault(key,[]).append(i)
 print(U[i][1],V[i][1],dict(c));json.dump(ex,open(U[i][1]+'_'+V[i][1]+'.json','w'))
for k in [30,28,26,29,25]:
 print(k,[sum(F(x[3]) in nums(x[-1]) and not x[4] for x in R if x[:2]==[k,a]) for a in A[:3]])
