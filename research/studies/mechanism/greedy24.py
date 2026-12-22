from trace23 import *
import sys
sys.path.insert(0,'../../repo')
from src.extract import last_boxed,to_decimal
for cutoff in (10,2):
 X=[];Z=[]
 for key,r in D.items():
  if not key.startswith('test'):continue
  gold=to_decimal(r['a'].split('####')[-1].strip())
  q=set(nums(r['q']))
  if gold is None or gold<cutoff or gold in q:continue
  m=list(dict.fromkeys(n for s in re.findall(r'<<[^<>]+=([^<>]+)>>',r['a']) for n in nums(s) if n>=cutoff and n not in q|{gold}))
  if not m:continue
  row=[];hits=[]
  for model in 'dgbs':
   y,t=r[model]
   a=set(nums(t.split('\\boxed')[0]))
   ans=to_decimal(last_boxed(t))
   k=0 if y else 1 if ans is None else 2 if gold in a else 3 if ans in m else 4 if set(m)<=a else 5 if m[0] in a else 6
   row.append(k)
   hits.append([y,int(m[0] in a),int(m[0] in list(dict.fromkeys(n for n in nums(t.split("\\boxed")[0]) if n>=cutoff and n not in q))[:2])])
  X.append(row);Z.append(hits)
 X=np.array(X)
 print(cutoff,len(X))
 for j in [0,2]:
  A,B=np.eye(7,dtype=int)[X[:,j:j+2]].transpose(1,0,2)
  print(j,A.sum(0),B.sum(0),[ci(x) for x in (B-A).T],ci((B-A)[:,5:].sum(1)))

 Z=np.array(Z)
 for i in [0,2]:
  for u,v in [(1,1),(0,0),(1,0),(0,1)]:
   h=Z[(Z[:,i,0]==u)&(Z[:,i+1,0]==v),i:i+2,1:]
   print(i,u,v,len(h),h.sum(0).tolist(),[ci(x) for x in (h[:,0]-h[:,1]).T])

