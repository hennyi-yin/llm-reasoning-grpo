from stats28 import *
from collections import Counter
import ast
def shape(l):return re.sub(r'[0-9. ]','',l[4])
def typ(l):
 s=shape(l);ops=re.findall(r'[-+*/]',s)
 return 'same' if len(set(ops))==1 else 'mixed' if set(ops)&set('*/') and set(ops)&set('+-') else 'other'
def num(l):return l[2] in l[3].split()
for a,b in [('direct','old'),('base','archive_sft')]:
 d,s=M[a],M[b];g=d-s;print(a,b)
 for h in (lambda l:not num(l),lambda l:len(re.findall(r'[-+*/]',l[4]))>2,lambda l:l[3].split()[1],typ):
  for t in sorted(set(map(h,L))):
   z=np.array([h(l)==t for l in L]);print(t,z.sum(),d[z,0].sum(),s[z,0].sum(),g[z].sum(0))
 shapes=sorted(set(map(shape,L)));Z=np.array([g[[shape(l)==h for l in L]].sum(0) for h in shapes]);n=np.array([sum(shape(l)==h for l in L) for h in shapes]);bidx=np.random.default_rng(2801).integers(len(n),size=(10000,len(n)));w=Z[bidx].sum(1)/n[bidx].sum(1)[:,None];print(len(n),'shape CI',np.round(100*np.quantile(np.column_stack([w[:,0],w[:,2]-w[:,3],w[:,3]-w[:,4],w[:,2]-w[:,4]]),[.025,.975],axis=0),2))