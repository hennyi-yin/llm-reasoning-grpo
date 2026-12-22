from common import *
from collections import Counter
V=json.load(open('scores'+sys.argv[1]+'.json'));A=list(V);M=json.load(open('meta.json'));ops='+-*/';D={r['id']:r for r in Q}
def ids(k,o=None):return sorted(i for i,(x,y,h,t,j) in M.items() if t==k and h==(o or h))
def alt(i,k):return M[i][-1]+'_'+k
def op(a,i):
 x,y,h,t,j=M[i];v=V[a][i][-1]
 if v=='NA':return '?'
 n=float(v);u=[x+y,x-y,x*y,x/y];return ops[u.index(n)] if n in u else 'c' if n in (x,y) else 'e'
def mat(I,k=0):return np.array([[V[a][i][k] for i in I] for a in A])
def ci(d):
 b=np.random.default_rng(3001).choice(d,(10000,len(d))).mean(1);return np.round(np.array([d.mean(),*np.quantile(b,[.025,.975])])*100,2)
def show(k,I):
 m=mat(I);print(k,len(I),m.sum(1),ci(m[0]-m[1]),'loose',mat(I,1).sum(1),'alt', [sum(op(a,i) in ops and op(a,i)!=M[i][2] for i in I) for a in A])
R=ids('raw');P=ids('flip');print(A)
for k in ['raw','neutral','hint','flip','calc']:show(k,ids(k))
for o in ops:
 show(o,ids('raw',o));show('story'+o,ids('story'+o));show('arith'+o,ids('arith'+o))
for k in ['neutral','raw']:
 m=mat(ids('hint'))-mat(ids(k));print('hint vs',k,m.sum(1),ci(m[1]-m[0]))
for k in ['story','arith']:
 m=np.array([mat(ids(k+o)) for o in ops]);print(k,'joint',m.prod(0).sum(1),'total',m.sum((0,2)),ci((m[:,0]-m[:,1]).mean(0)))
for a in A:
 print(a,'joint',sum(V[a][i][0]*V[a][alt(i,'raw')][0] for i in P),'stick',[i for i in P if op(a,i)==M[alt(i,'raw')][2]],'raw errors',Counter(op(a,i) for i in R if not V[a][i][0]),'flip errors',[i[:4]+op(a,i) for i in P if not V[a][i][0]])
for a,b in [A[:2],A[:2][::-1]]:
 I=[i for i in R if V[a][i][0] and not V[b][i][0]];print(a,'only',len(I),Counter(op(b,i) for i in I),'rescued',sum(V[b][alt(i,'hint')][0] for i in I),'neutral',sum(V[b][alt(i,'neutral')][0] for i in I))
