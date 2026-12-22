import json,sys,numpy as np
D=json.load(open('results-'+(sys.argv[1] if len(sys.argv)>1 else '4')+'.json'));K=list(D['old']);R=np.random.default_rng(2501)
B=R.integers(20,size=(10000,20));W=R.integers(30,size=(10000,20,30))+30*np.arange(20)[None,:,None]
def ci(x):
 f=x.reshape(20,30).mean(1)
 return np.round(100*np.r_[x.mean(),np.quantile(f[B].mean(1),[.025,.975]),np.quantile(x[W].mean((1,2)),[.025,.975])],2)
for u,v in [('direct','old'),('base','archive_sft')]:
 if u not in D:continue
 for j in [0,1]:
  d,s=[{k:np.array(D[a][k])[:,j] for k in K} for a in [u,v]]
  G={k:d[k]-s[k] for k in K};print(u,v,j)
  for k,l in [('none',None),('expr','result'),('role','neutral'),('both','neutral'),('named','neutral'),('role','none'),('sub',None),('math',None)]:
   x=G[k] if not l else G[l]-G[k]
   print(k,l,ci(x), 'old gain',ci(s[k]-s[l]) if l else '')
  if j:continue
  print('families',*K)
  for f in range(20):print(f,*[G[k][30*f:30*f+30].sum() for k in K])
  for a,m in [(u,d),(v,s)]:
   y=m['none'];mid=np.array(D[a]['none'])[:,4];print(a,'no hint errors',sum(1-y),'mid missing',sum((1-y)*(1-mid)),'sub+math correct',sum((1-y)*m['sub']*m['math']))
   for k in K[1:7]:print(k,'fixed broken',sum((1-y)*m[k]),sum(y*(1-m[k])))
