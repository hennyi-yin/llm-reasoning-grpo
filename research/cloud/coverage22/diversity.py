from audit import *
M={}
for a in P:
 rows=sum((json.load(gzip.open(root/f'{a}-{i:03}.json.gz'))['rows'] for i in range(0,500,50)),[])
 items=[]
 for r in rows:
  cols=[]
  for kind in ('valid','wrong'):
   v=Counter(number(s[4]) for s in r['samples'] if s[4]!=None and (kind=='valid' or not s[0]))
   n=sum(v.values());k=8 if kind=='valid' else 4
   collision=sum(j*(j-1) for j in v.values())/(n*(n-1)) if n>=2 else np.nan
   rich=sum(1-choose(n-j,k)/choose(n,k) for j in v.values()) if n>=k else np.nan
   cols.extend([collision,rich])
  items.append(cols)
 M[a]=np.array(items)
for a,b in [('base','archive_sft'),('direct','old')]:
 if b not in P:continue
 for i,col in enumerate(['valid collision','valid unique8','wrong collision','wrong unique4']):
  x=M[a][:,i];y=M[b][:,i];u=np.isfinite(x)&np.isfinite(y);n=u.sum()
  if not n:continue
  d=y[u]-x[u];idx=np.random.default_rng(42).integers(0,n,(10000,n))
  print(a,b,col,n,np.round([x[u].mean(),y[u].mean(),d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])],5))
