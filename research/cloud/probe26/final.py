from leak import *
E=load('follow');Z=load('main');X=arr(Z);V=arr(Z,7);F=rates(True,'old');h=sum(F[k] for k in ('redocount','swapcount','redolatecount','swaplatecount'))>0
rng=np.random.default_rng(2631)
for a,b in [('direct','old'),('base','archive_sft')]:
 for k in ('none','repeat'):
  d=X[a][k]-X[b][k];p=d[h];q=d[~h];t=p[rng.integers(len(p),size=(10000,len(p)))].mean(1)-q[rng.integers(len(q),size=(10000,len(q)))].mean(1);print(a,k,np.round(100*np.r_[p.mean(),q.mean(),p.mean()-q.mean(),np.quantile(t,[.025,.975])],2))
W=json.load(open('follow.json'));M={q['id']:q for q in W}
for a in ('old','direct'):
 v=arr(E,7)[a];u=arr(E)[a];j=S.index('train-7202');print(a,[V[a][k][j] for k in ('none','repeat','words','code','count')],[(k,v[k][j],M['train-7202-'+k]['decoy']) for k in ('redocount','swapcount')]);print('care',ci(u['carenone']-X[a]['none']))
