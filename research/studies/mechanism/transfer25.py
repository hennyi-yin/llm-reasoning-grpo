from trace23 import *
import sys
sys.path.insert(0,'../../repo')
from src.extract import last_boxed,to_decimal
def rhs(s):
 s=s.split('\\boxed')[0].replace('{','').replace('}','').replace('\\,','').replace('$','').replace('\\(','').replace('\\[','')
 return [Decimal(t.replace(',','')) for t in re.findall(r'=\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d.]\d)(?!\d)(?!\s*[/+*\-]|\s*\\(?:times|div|cdot))',s)]
for split in ['test','train']:
 A=[];L=[];ids=[]
 for key,r in D.items():
  if not key.startswith(split):continue
  q=set(nums(r['q']));answer=r['a'];g=to_decimal(answer.split('####')[-1].strip())
  allsteps=re.findall(r'<<([^<>]+)=([^<>]+)>>',answer)
  m=list(dict.fromkeys(n for _,s in allsteps for n in nums(s) if n>=10 and n not in q|{g}))
  unused=sorted(n for n in q if n>=10 and n not in set(nums(answer)))
  row=[]
  for name in 'dg':
   y,t=r[name];z=rhs(t);v=to_decimal(last_boxed(t))
   row.append([y,int(bool(m) and m[0] in z),int(bool(m) and z[:1]==m[:1]),int(bool(m) and m[0] in nums(t.split('\\boxed')[0])),int(not y and g in z[:-1] and v==z[-1]),int(not y and g in z),int(not y and any(n in nums(t.split('\\boxed')[0]) for n in unused))])
  L.append([bool(unused),bool(m and g and g>=10 and g not in q),len(m),len(q)])
  A.append(row);ids.append(key)
 X=np.array(A);W=np.array(L);gap=X[:,0,0]-X[:,1,0]
 print(split,len(A),X.sum(0))
 for h in [W[:,0]==0,W[:,0]==1,W[:,1]==1]:
  print('n correct counts gap',sum(h),X[h].sum(0).tolist(),ci(gap[h]))
 h=W[:,1]==1
 for j in (1,2,3):
  for u,v in [(1,1),(1,0),(0,1),(0,0)]:
   t=(X[:,0,j]==u)&(X[:,1,j]==v)&h
   print(j,u,v,sum(t),X[t,:,0].sum(0),ci(gap[t]))
 for i in np.flatnonzero((W[:,0]==1)&(X[:,1,6]==1))[:5]:print(ids[i],D[ids[i]]['q'][:135])
