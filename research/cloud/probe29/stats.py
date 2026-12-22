from common import *
V=json.load(open('scores'+sys.argv[1]+'.json'));rng=np.random.default_rng(2901);J={n:rng.integers(n,size=(10000,n)) for n in (54,120,400)};fam=sorted(set(l[1] for l in L));B=rng.integers(len(fam),size=(10000,len(fam)))
def ci(x):return np.round(100*np.r_[x.mean(),np.quantile(x[J[len(x)]].mean(1),[.025,.975])],2).tolist()
def cluster(x):
 z=np.array([[sum(x[j] for j,l in enumerate(L) if l[1]==f),sum(l[1]==f for l in L)] for f in fam]);u,v=z[B].sum(1).T;return np.round(100*np.quantile(u/v,[.025,.975]),2).tolist()
def tab(d,j=0):
 t={k:np.array([d[i+'-'+k][j] for i,*_ in L]) for k in K};t['ref']=np.array([d[f'r{i}-raw'][j] for i in R]);p=np.array([[[d[f'p{i}-{k}{z}'][j] for z in (0,1)] for k in range(4)] for i in range(120)]);t.update(many=p[:,:3,1].mean(1),one=p[:,3,1],same=p[:,:3,0].mean(1),same1=p[:,3,0],all3=p[:,:3,1].min(1),all8=p.min((1,2)));return t
