from audit import *
rng=np.random.default_rng(2701);B=rng.integers(16,size=(10000,16));C=rng.integers(500,size=(10000,500))
def ci(x):
 x=np.asarray(x,dtype=float);t=x if len(x)==500 else x.reshape(16,-1).mean(1);b=C if len(x)==500 else B
 return np.round(100*np.r_[t.mean(),np.quantile(t[b].mean(1),[.025,.975])],2).tolist()
def measure(V,j=0):
 T={k:np.array([V[s+'-'+k][j] for s in S]) for k in K};H={k:np.array([[V[f'{p}-{g}-{k}'][j] for g in range(2)] for p in range(384)]) for k in Z}
 X=np.stack([H[k] for k in Z[:4]],axis=2);L=np.array([[[V[f'{p}-{g}-{k}'][5] for k in Z[:4]] for g in range(2)] for p in range(384)])
 O=np.array([[[str(to_decimal(D[f'{p}-{1-g}-{k}']['gold']).normalize()) for k in Z[:4]] for g in range(2)] for p in range(384)])
 irr=L[:,[0,1],:][:,:,[1,0,3,2]].copy();irr[:,1]=L[:,1,[2,3,0,1]]
 rel=L[:,:,[2,3,0,1]].copy();rel[:,1]=L[:,1,[1,0,3,2]]
 H.update(full=X.mean((1,2)),all8=X.min((1,2)),switch=X.min(1).mean(1),other=(L==O).mean((1,2)),invflip=((L!=irr)&(L!='NA')&(irr!='NA')).mean((1,2)),relstuck=((L==rel)&(L!='NA')).mean((1,2)),same=((L[:,0]==L[:,1])&(L[:,0]!='NA')).mean(1))
 return H,T
if __name__=='__main__':
 M=json.load(open('out'+sys.argv[1]+'.json'))
 for j in (0,4):
  for u,v in [('direct','old'),('base','archive_sft')]:
   if u not in M:continue
   (d,a),(s,b)=measure(M[u],j),measure(M[v],j);print(u,v,j)
   for k in ['00','short','full','all8','switch','other','invflip','relstuck','same']:
    if not j:print(k,round(100*d[k].mean(),2),round(100*s[k].mean(),2),ci(d[k]-s[k]))
   for k,l in [('short','00'),('goal','plan'),('goal','00')]:print('syn',k,l,ci(d[k]-d[l]),ci(s[k]-s[l]),ci((s[k]-s[l])-(d[k]-d[l])))
   print('rawgap',ci(a['raw']-b['raw']))
   for k,l in [('goal','plan'),('goal','raw'),('goal','care'),('care','raw')]:print('dev',k,l,ci(a[k]-a[l]),ci(b[k]-b[l]),ci((b[k]-b[l])-(a[k]-a[l])))
