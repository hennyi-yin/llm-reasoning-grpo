from leak import *
Z=load('main');X=arr(Z);V=arr(Z,7);T={a:rates(False,a) for a in Z}
for a in A:
 d=X[a];v=V[a];u=T[a];print(a)
 for k,l in [('count','words'),('latecount','latewords'),('code','words'),('latecode','latewords'),('words','none'),('count','none'),('repeat','none')]:
  x=d[l]-d[k];print(k,l,'harms fixes changes uses_on_harms',sum(x>0),sum(x<0),sum(v[k]!=v[l]),sum((x>0)*u[k]))
for a,b in [('direct','old'),('base','archive_sft')]:
 d,s=X[a],X[b];t=d['none']*s['none']*d['repeat']*s['repeat'];g={k:d[k]-s[k] for k in K};print(a,b,'stable joint n',t.sum())
 z=np.flatnonzero(t);J=np.random.default_rng(2630).choice(z,(10000,len(z)))
 for k,l in [('count','words'),('count','code'),('latecount','latewords'),('words','none'),('latewords','none')]:
  x=g[k]-g[l];print(k,l,'stable',np.round(100*np.r_[x[z].mean(),np.quantile(x[J].mean(1),[.025,.975])],2),'all 500',ci(x))
 for a0 in [a,b]:print(a0,'consistent',t@np.prod(list(X[a0].values()),axis=0))
for k,l in [('count','words'),('latecount','latewords'),('count','none')]:
 x=[X[a][l]-X[a][k] for a in A];print('interaction change',k,l,ci(x[1]-x[0]-x[3]+x[2]))
