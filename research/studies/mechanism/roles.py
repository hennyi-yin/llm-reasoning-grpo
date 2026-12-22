from trace23 import *
from collections import defaultdict
a=json.load(open('holdkeys.json'))
c=defaultdict(Counter)
for line in open('holdlabels.txt'):
 i,t,reason=line.split()
 k,m=a[int(i)];assert not D[k][m][0]
 c[m][t]+=1
print(c)
for split,arms in [('train','sgd'),('test','bsgd')]:
 for m in arms:
  C=Counter()
  for k,v in D.items():
   if not k.startswith(split) or k in skip:continue
   operands=set(n for expr in re.findall(r'<<([^<>]+)=.*?>>',v['a']) for n in nums(expr))
   q={x for x in nums(v['q']) if x>=3} & operands
   if len(q)<2:continue
   y,t=v[m];body=t.split('\\boxed')[0]
   lost=q-set(nums(body))
   C[bool(lost),y]+=1
  print(split,m,'missing wrong/right',C[1,0],C[1,1],'complete wrong/right',C[0,0],C[0,1])
