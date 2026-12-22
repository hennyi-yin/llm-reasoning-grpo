from stats28 import *
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):from decode import U
R={};deep=np.array([len(re.findall(r'[-+*/]',l[4]))>2 for l in L]);groups={}
for a,t in M.items():
 d,_=read(a);r=t.copy()
 for j,(i,q,g,*_) in enumerate(L):
  for h,k in enumerate(K):
   x=d[i+'-'+k];s=x['text'];end=s.strip().splitlines()[-1] if s.strip() else '';ns=re.findall(r'(?<![\d.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',end)
   if to_decimal(last_boxed(s))==None and x['stop']=='stop' and len(ns)==1 and '=' not in end:r[j,h]=int(to_decimal(ns[0])==to_decimal(g))
 R[a]=r;print(a,r.sum(0),'strict shallow deep',t[~deep,0].sum(),t[deep,0].sum())
for V in [M,R]:
 for a,b in [('direct','old'),('base','archive_sft'),('direct','base'),('old','archive_sft')]:
  z=V[a][:,0]-V[b][:,0];w=deep[idx];v=z[idx];m=(v*w).sum(1)/w.sum(1)-(v*~w).sum(1)/(~w).sum(1);print(a,b,ci(z),round(z[deep].mean()-z[~deep].mean(),3),np.round(100*np.quantile(m,[.025,.975]),2))
from collections import Counter
for a,b in U.items():
 print(a,Counter(x[1] for x in b[deep]),Counter(x[1] for x in b[~deep]))
for h in [True,False]:
 g=M['direct']-M['old'];print(h,'stable',np.sum((g[:,0]==1)&(g[:,1]==1)&(deep==h)),np.sum((g[:,0]==-1)&(g[:,1]==-1)&(deep==h)))
