from verify import *
for arm in arms:
 C=collections.Counter(); E=collections.Counter()
 for j in range(0,1440,120):
  d=json.load(gzip.open(P/f'{arm}-{j:03}.json.gz'))
  for x,r in zip(d['rows'],Q[j:j+120],strict=True):
   if r['kind']!='pair':continue
   ans=to_decimal(last_boxed(x['text']));opp=G[f"{r['p']}-{1-r['swap']}-pair"]
   lab='correct' if x['score'] else 'opposite' if ans==opp else 'missing' if ans is None else 'other'
   C[r['target'],lab]+=1; E[r['family'],lab]+=1
 print(arm, [[C[t,k] for k in ['correct','opposite','other','missing']] for t in range(2)],'opposite by family',[E[t,'opposite'] for t in range(6)])
for a,b in [('base','archive_sft'),('direct','old')]:
 for k in ['pair','single','expr']:
  u,v=Z[a,k][:,0],Z[b,k][:,0];print(a,b,k,'wins losses',int(sum(u>v)),int(sum(u<v)))
 print('opposite gap',ci((Z[b,'pair'][:,4]-Z[a,'pair'][:,4])/2))
 for i in range(6):
  v=[Z[m,'pair'][:,0]-Z[m,'single'][:,0] for m in [a,b]];print(i,round(100*np.delete((v[0]-v[1]).reshape(6,40),i,axis=0).mean(),2))
