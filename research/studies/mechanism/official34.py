from branches34 import *
import csv,random
arms=['ablation','grpo','sft','base']
def nums(s):
 return {int(x) for x in re.findall(r'(?<![.\d])\d+(?!\d|\.\d)',re.sub(r'(?<=\d),(?=\d)','',s))}
def rec(a,i):
 x,o,y,g=W[i];c,s=D[a,i];s=re.sub(r'(?<=\d),(?=\d)','',s).replace('?','-')
 n=nums(s.split('The final answer is')[0].split('\\boxed')[0])
 eq={int(t) for t in re.findall(r'=\s*\$?\s*(\d+)(?!\d|\.\d)',s)}
 ok={x,y}<=n;both={x,y}<=eq
 z=re.findall(r'\\boxed\{\s*\$?(-?\d+)\s*\}',s)
 r=int(z[-1]) if z else None
 return [c,int(not c and not ok),int(not c and ok),int(not c and both),int(not c and r in {x,y}),int(not c and (r==x+y if o=='-' else r in (x-y,y-x))),int(not c and len({x,y}&n)==1),int(c and not ok)]
def total(a,L):return [sum(t) for t in zip(*(rec(a,i) for i in L))]
L=[i for i,(x,o,y,g) in W.items() if o in '+-' and len({x,y,x+y,abs(x-y)})==4 and not {x,y}&nums(Q[i]['question']) and min(x,y)>1]
assert all(sum(D[a,i][0] for i in range(1319))==k for a,k in zip(arms,[981,843,787,910]))
with open('official34.csv','w',newline='') as file:
 w=csv.writer(file);w.writerow('id x op y gold arm correct missing present eq copy opposite one correct_missing'.split())
 for i in L:
  for a in arms:w.writerow([i,*W[i],a,*rec(a,i)])
for S in [L,[i for i in L if W[i][1]=='+'],[i for i in L if W[i][1]=='-']]:
 print('N',len(S))
 for a in arms:print(a,total(a,S))
 for a,b in [arms[:2],arms[1::-1]]:
  J=[i for i in S if D[a,i][0] and not D[b,i][0]]
  print(b,'only wrong',len(J),total(b,J),[i for i in J if rec(b,i)[3]])
r=random.Random(3401)
for j in [0,1,2]:
 v=[rec('ablation',i)[j]-rec('grpo',i)[j] for i in L];b=sorted(sum(r.choices(v,k=len(L))) for _ in range(10000));print(j,sum(v),b[249],b[9749])
