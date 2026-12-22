from audit28 import *
M={a:np.array(v) for a,v in json.load(open('scores.json')).items()};idx=np.random.default_rng(2801).integers(len(L),size=(10000,len(L)))
def ci(x):return np.round(100*np.r_[x.mean(),np.quantile(x[idx].mean(1),[.025,.975])],2).tolist()
if __name__=='__main__':
 for a,t in M.items():
  d,_=read(a);print(a,t.sum(0),'flip',sum(t[:,0]!=t[:,1]),'miss clip n',*[round(z,2) for z in (sum(to_decimal(last_boxed(d[i+'-raw']['text']))==None for i,*_ in L),sum(d[i+'-raw']['stop']=='length' for i,*_ in L),sum(d[i+'-raw']['n'] for i,*_ in L)/450)])
 for a,b in [('direct','old'),('base','archive_sft')]:
  u,v=M[a],M[b];g=u-v;print(a,b,ci(g[:,0]),sum(g[:,0]>0),sum(g[:,0]<0))
  for j,k in [(3,2),(4,3),(4,2),(4,0),(5,0),(2,0)]:print(K[j],K[k],ci(g[:,k]-g[:,j]),ci(v[:,j]-v[:,k]))
  for src in sorted(set(l[-1] for l in L)):
   z=g[[l[-1]==src for l in L]];print(src,len(z),z.sum(0))
