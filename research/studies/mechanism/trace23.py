from pathlib import Path
import os,json,re,numpy as np
from decimal import Decimal
from collections import Counter
os.chdir(Path(__file__).resolve().parent)
D=json.load(open('data.json'));skip={k for k,m in json.load(open('keys.json'))}|{'train-801'}
num=r'(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)'
def nums(s):return [Decimal(v.replace(',','')) for v in re.findall(num,s)]
def ci(d):
 if not len(d):return []
 v,c=np.unique(d,return_counts=True); a=np.random.default_rng(23).multinomial(len(d),c/len(d),10000)@v
 return np.round(100*np.r_[sum(d),np.quantile(a,[.025,.975])]/len(d),2).tolist()
def audit(split,a,b,cut=2,limit=None):
 V=[]
 for k,v in D.items():
  if not k.startswith(split) or k in skip:continue
  q=set(nums(v['q']));gold=set(nums(v['a'].split('####')[-1]))
  pairs=re.findall(r'<<([^<>]+)=([^<>]+)>>',v['a'])
  mid=list(dict.fromkeys(n for _,s in pairs for n in nums(s) if n not in q|gold and n>=cut))
  if not mid:continue
  vals=[]
  for m in [a,b]:
   y,t=v[m]
   seq=list(dict.fromkeys(n for n in nums(t.split('\\boxed')[0]) if n not in q and n>=cut))[:limit]
   vals.append([int(mid[0] in seq),int(set(mid)<=set(seq)),y])
  V.append([len(mid),*vals[0],*vals[1]])
 X=np.array(V)
 for L in [1,2]:
  x=X[X[:,0]>=L];_,f,h,y,g,j,z=x.T
  print(split,a,b,cut,limit,L,len(x),'first/all/acc',x[:,1:].sum(0),'diff',ci(f-g),ci(h-j),ci(y-z))
  if cut==2 and limit is None:
   for lab,mask in [('bothfirst',f*g),('bothall',h*j),('onlyA',h*(1-j)),('onlyB',j*(1-h)),('neither',(1-h)*(1-j))]:
    print(lab,mask.sum(),int(y@mask),int(z@mask),int((y-z)@mask))
   if L==2:print('later vs first',ci((h-j)-(f-g)))
if __name__=='__main__':
 for split,a,b in [('train','d','g'),('test','d','g'),('test','b','s')]:
  for cut,limit in [(2,None),(10,None),(2,4)]:audit(split,a,b,cut,limit)
