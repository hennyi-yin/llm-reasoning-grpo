from common import *
V=json.load(open('scores'+sys.argv[1]+'.json'));I=sorted(V['direct']);G={x['id']:int(x['gold']) for x in Q}
S=np.arange(180);r=np.random.default_rng(3301);B=r.integers(180,size=(10000,180))
def arr(x):return np.array(x,int).reshape(180,2,2,2)
Y=arr([G[i] for i in I]);assert np.all(Y==Y[:,:1,:1,:]) and np.all(Y!=Y[...,::-1])
T={}
for a,w in V.items():
 C,L,M,E,N,P=[arr([int(w[i][j]) if j!=5 else int(float(w[i][j])) if w[i][j]!='NA' and float(w[i][j]).is_integer() and abs(float(w[i][j]))<100000 else -9999999 for i in I]) for j in range(6)]
 R=(P==Y[...,::-1]).astype(int);assert not (R*C).any()
 def flip(z):return (np.diff(C,axis=z)!=0).sum(axis=(1,2,3))
 def cnt(x):return x.reshape(180,-1).sum(1)
 T[a]=np.array([cnt(C),cnt(R),cnt(L),cnt(M),cnt(E),flip(1),flip(2),cnt(C.prod(3)),cnt((P[...,0]==P[...,1])&(P[...,0]!=-9999999)),cnt((C+R).prod(3)*R.sum(3).__eq__(1)),cnt(C[:,:,0,0]+C[:,:,1,1]),cnt(C[:,:,0,1]+C[:,:,1,0]),cnt(C.prod((1,2,3)))])
 print(a,T[a].sum(1),round(N.mean(),1))
D,O=list(T.values())[:2];diff=D-O
for j in [0,1,2,5,6,7,8,9,10,11,12]:
 u=diff[j]*(-1 if j==1 else 1);print(j,u.sum(),np.quantile(u[B].sum(1),[.025,.975]),u[S%10<5].sum(),u[S%10>=5].sum())
for f in range(10):
 print(f,*[','.join(map(str,t[[0,1,5,6,9]][:,S%10==f].sum(1))) for t in T.values()])
