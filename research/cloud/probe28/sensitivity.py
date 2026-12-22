from stats28 import *
from collections import Counter
n=np.array([len(re.findall(r'[-+*/]',l[4])) for l in L]);sh=np.array([re.sub(r'[.0-9 ]','',l[4]) for l in L]);mixed=np.array([bool(re.search('[-+]',x) and re.search('[*/]',x)) for x in sh]);w=np.isin(sh,['(/)-((-(/)*)/)','((-(/)*)/)-(/)']);z=M['direct']-M['old'];print('weights');
for j in np.where(w)[0]:print(L[j][0],L[j][4],*[int(t[j,0]) for t in M.values()])
for h in [~w,n<=3,~w&(n<=4),~w&mixed,~mixed,n==3,n==4,n>=5]:
 t=z[h,0];s=n[h]>2;print(len(t),sum(~s),t[~s].sum(),sum(s),t[s].sum())
 if s.any() and not s.all():
  b=np.random.default_rng(2801).integers(len(t),size=(10000,len(t)));v=t[b];m=s[b];print(np.round(100*np.nanquantile((v*m).sum(1)/m.sum(1)-(v*~m).sum(1)/(~m).sum(1),[.025,.5,.975]),2))
for a in A[:2]:
 d,_=read(a);i=L[np.where(w)[0][0]][0];print(a,i,d[i+'-raw']['text'][-500:])