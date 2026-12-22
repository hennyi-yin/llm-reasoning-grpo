from stats import *
parallel={150,205,602,734,1008,1023,1306,1408,1599,1689,359,2195,2226,2370,400,2272}
h=np.array([int(l[0]) not in parallel for l in L]);print('downstream',sum(h))
for a,b in [('direct','old'),('base','archive_sft')]:
 if a not in V:continue
 for z in (h,~h):
  print('group',a,b,sum(z));d,s=[tab(V[t]) for t in (a,b)];g={k:d[k][z]-s[k][z] for k in K};I=np.random.default_rng(2901).integers(sum(z),size=(10000,sum(z)))
  for k in ['raw','pad','scope','subraw','subpad','subscope']:print(k,d[k][z].sum(),s[k][z].sum())
  for v in [g['pad']-g['scope'],g['subpad']-g['subscope']]:print(np.round(100*np.r_[v.mean(),np.quantile(v[I].mean(1),[.025,.975])],2))