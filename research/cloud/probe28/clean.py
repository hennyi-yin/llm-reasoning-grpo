from stats28 import *
from fractions import Fraction
import operator
Z=[];W={};H={}
for i,q,g,e,f,src in L:
 x,o,y=e.split();v={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.truediv}[o](Fraction(x),Fraction(y));ns=re.findall(r'\d+(?:\.\d+)?',q.replace(',',''));r=re.findall(r'\d+(?:\.\d+)?',f);ok=len(r)==len(set(r)) and all(ns.count(n)==1 for n in r) and g not in r and v!=int(g) and v.denominator==1 and v>0 and str(v) not in r
 Z.append(ok);W[i]=v
Z=np.array(Z);print('subset',Z.sum())
for a,t in M.items():
 d,_=read(a);H[a]=np.array([[int((v:=to_decimal(last_boxed(d[i+'-'+k]['text'])))!=None and Fraction(v)==W[i] and W[i]!=int(g)) for k in K] for i,q,g,*_ in L]);print(a,t[Z].sum(0),H[a][Z].sum(0),H[a].sum(0))
for a,b in [('direct','old'),('base','archive_sft')]:
 g=M[a]-M[b];m=H[b]-H[a];print(a,b)
 for h in [np.ones(len(L),bool),Z]:
  J=np.random.default_rng(2801).integers(h.sum(),size=(10000,h.sum()))
  for x in [g[:,0],g[:,3]-g[:,4],m[:,4]-m[:,3],m[:,0]]:
   y=x[h];print(int(y.sum()),np.round(100*np.r_[y.mean(),np.quantile(y[J].mean(1),[.025,.975])],2))
for j in np.where(Z*(M['old'][:,0]*M['old'][:,3]*H['old'][:,4]*M['direct'][:,4]))[0]:print('example',j,L[j][:5])