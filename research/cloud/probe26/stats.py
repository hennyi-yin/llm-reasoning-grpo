from audit import *
from scan import U
B=np.random.default_rng(2601).integers(500,size=(10000,500))
def ci(x):
 x=np.asarray(x,dtype=float);return np.round(100*np.r_[x.mean(),np.quantile(x[B].mean(1),[.025,.975])],2).tolist()
def load(mode):return json.load(open(mode+'.out'))
def arr(z,j=0):return {a:{k:np.array([r[j] if r else -1 for r in l]) for k,l in d.items()} for a,d in z.items()}
if __name__=='__main__':
 Z=load(sys.argv[1]);D=arr(Z);H=arr(Z,4);V=arr(Z,7)
 for a,d in D.items():
  print(a,'stable correct',np.prod(list(d.values()),0).sum(),'parsed flips vs repeat',sum(V[a]['none']!=V[a]['repeat']))
  for k in K[1:]:
   x=d['none']-d[k];print(k,'harm repair',sum(x>0),sum(x<0),ci(x),'mentions on harmed',sum((x>0)*H[a][k]))
 for a,b in [('direct','old'),('base','archive_sft')]:
  if a not in D:continue
  d,s=D[a],D[b];both=d['none']*s['none'];stable=both*d['repeat']*s['repeat'];g={k:d[k]-s[k] for k in K};print(a,b,'joint',both.sum(),stable.sum(),'clean',ci(g['none']))
  for k,l in [('count','words'),('count','code'),('count','none'),('code','words'),('words','none'),('latecount','latewords'),('latecount','latecode'),('latecount','count'),('repeat','none')]:
   print(k,l,'d s interaction',ci(d[l]-d[k]),ci(s[l]-s[k]),ci(g[k]-g[l]),'joint diff counts',both@(g[k]-g[l]),stable@(g[k]-g[l]))
  print('position',ci(g['latecount']-g['latewords']-g['count']+g['words']))
  for k in K:print(k,'joint retained',both@d[k],both@s[k],stable@d[k],stable@s[k])
  for h in [np.array([i in U for i in S]),np.array([i not in U for i in S])]:print('native n',h.sum(),'clean net',sum(h*g['none']),'count interaction net',sum(h*(g['count']-g['words'])))
  for j in [1,4]:
   L=arr(Z,j);print('relax/mention',j,ci((L[a]['count']-L[b]['count'])-(L[a]['words']-L[b]['words'])))
