from stats import *
D={r['id']:r for r in Q}
for j in [0,1]:
 T={a:tab(d,j) for a,d in V.items()}
 for a,d in V.items():
  x=T[a];print(j,a,*[int(x[k].sum()) for k in K],sum(x['ref']),sum(x['raw']!=x['repeat']))
  if j:continue
  bad=[];arr=[]
  for i,(_,a0,b,c,r,h) in enumerate(P):
   z=[]
   for k,m in enumerate([a0*b*r,a0*b*r,b*b*r,a0*b*r]):
    key=f'p{i}-{k}1';v=to_decimal(d[key][5]) if d[key][5]!='NA' else None;assert int(D[key]['gold'])==m*c//[a0,b,b,1][k]+h;z.append(int(v==m*c+h));
   bad.append(z[:3]);arr.append([d[f'p{i}-{k}{w}'][0] for k in range(4) for w in [0,1]])
  x['bad']=np.mean(bad,axis=1);print('p',a,np.sum(arr,0),'bad',np.sum(bad),'all3/8',x['all3'].sum(),x['all8'].sum())
 for u,v in [('direct','old'),('base','archive_sft')]:
  if u not in T:continue
  print('contrast',j,u,v);d,s=T[u],T[v];g={k:d[k]-s[k] for k in d}
  for k in ['raw','scope','subraw','subscope','ref','many','one','same','same1','all3','all8','bad']:
   if k in g:print(k,ci(g[k]))
  for k,l in [('scope','pad'),('subscope','subpad'),('scope','raw'),('scope','unit'),('full','null'),('alt','pad'),('guided','plan'),('one','many'),('same','many')]:print(k,l,ci(g[l]-g[k]),cluster(g[l]-g[k]) if len(g[l])==54 else [],ci(s[k]-s[l]))