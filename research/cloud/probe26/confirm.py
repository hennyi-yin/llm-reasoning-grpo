from leak import *
E=load('follow');Z=load('main');X=arr(Z);Y=arr(E);V=arr(E,7);F={a:rates(True,a) for a in E}
ids=np.flatnonzero(Y['old']['cut']>=0)
for a in ['direct','old']:
 print(a,'natural cut',[(k,int(X[a][k][ids].sum())) for k in K]);print('cut',Y[a]['cut'][ids].sum())
 for k in ('count','latecount'):
  r,s='redo'+k,'swap'+k;v=V[a];t=F[a][r]*F[a][s];diff=v[r]!=v[s];both=(X[a]['none']*X[a]['repeat']);print(k,'paired answer flips',diff.sum(),'both used, changed, clean stable right',sum(t),sum(t*diff),sum(t*diff*both))
for k in ('count','latecount'):
 def f(a):return Y[a]['redo'+k]-Y[a]['swap'+k]
 print(k,'other value accuracy interaction',ci(f('old')-f('direct')))
for k in ('none','count'):
 for a in ['direct','old']:
  x=Y[a]['focus'+k]-Y[a]['care'+k];print(k,a,sum(x>0),sum(x<0))
print('cut rows')
for i in ids:print(S[i],*[str(X[a]['none'][i])+str(X[a]['repeat'][i])+str(Y[a]['cut'][i]) for a in ['direct','old']])
