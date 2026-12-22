from stats import D,ci,np
for u,v in [('direct','old'),('base','archive_sft')]:
 if u not in D:continue
 Y={a:{k:np.asarray(z)[:,0] for k,z in D[a].items()} for a in (u,v)}
 d,s=Y[u],Y[v];G={k:d[k]-s[k] for k in d}
 print('EXTRA',u,v)
 for k in ['none','neutral','role','expr','result','both','named','sub','math']:
  gap=G[k];f=gap.reshape(20,30).sum(1);loo=(gap.sum()-f)/570
  print(k,ci(gap),np.round([100*loo.min(),100*loo.max()],2),'positive',sum(f>0))
 for a in [u,v]:
  m=Y[a];z=np.array(D[a]['none'])[:,4];w=1-m['none'];print('errors partition',a)
  for i in (0,1):
   for j in (0,1):
    e=w*(m['sub']==i)*(m['math']==j)
    print(i,j,e.sum(),sum(e*z),*[sum(m[k]*e) for k in ('neutral','role','expr','result','both','named')])
 common=d['sub']*s['sub']*d['math']*s['math'];print('joint',sum(common),*[sum(G[k]*common) for k in d]);print('gap joint',ci(common*G['none']))
 print('role minus neutral per model',ci(s['role']-s['neutral']),ci(d['role']-d['neutral']))
 print('named minus result interaction',ci(G['result']-G['named']))
 print('mention diff',ci(np.array(D[u]['none'])[:,4]-np.array(D[v]['none'])[:,4]))
 for k in ['role','named','both','expr','result']:
  good=(1-s['none'])*s[k]-(1-d['none'])*d[k];bad=(1-s[k])*s['none']-(1-d[k])*d['none']
  print('rescue harm',k,ci(good),ci(bad))
