exec(open('rhs.py').read().split('for a in sys.argv')[0])
from judge.src.rewards import correctness_reward
T=json.load(open('follow.json'));R=json.load(open('results-4.json'));assert len(T)==len({x['id'] for x in T})==2400
K=['control','short','unrelated','repeat','mainrepeat'];F=set();H={};B=np.random.default_rng(2502).integers(16,size=(10000,16))
def boot(x):
 f=x.reshape(16,30).mean(1);return np.round(100*np.r_[x.mean(),np.quantile(f[B].mean(1),[.025,.975])],2)
for a in ['direct','old']:
 V={k:np.full((480,5),-1,int) for k in K}
 for j in range(0,2400,120):
  d=json.load(gzip.open(f'follow/{a}-{j:03}.json.gz'));assert d['arm']==a;F.add(d['prompts'])
  for q,x in zip(T[j:j+120],d['rows'],strict=True):
   assert x['id']==q['id'];p,k=q['id'].split('-');p=int(p);s=x['text'];z=rhs(s);g=int(q['gold']);v=to_decimal(last_boxed(s));y=int(correctness_reward([s],[q['gold']])[0]);assert y==x['score']
   V[k][p]=[y,g in z,int(not y and g in z[:-1] and z[-1]==v),v is None,x['stop']=='length']
 assert len(F)==1 and all((v>=0).all() for v in V.values());print(a)
 H[a]={k:v[:,0] for k,v in V.items()};H[a]['none']=np.array(R[a]['none'])[:480,0];H[a]['sub']=np.array(R[a]['sub'])[:480,0]
 for k in K:
  x=H[a][k];z=H[a]['control' if k!='mainrepeat' else 'none'];print(k,V[k].sum(0),boot(x-z),'wins losses',sum(x>z),sum(x<z))
 print('retest flips',sum(H[a]['control']!=H[a]['sub']))
print(F);d,o=H.values();G={k:d[k]-o[k] for k in d}
for k in G:print(k,boot(G[k]),'gap closed',boot(G['none' if k=='mainrepeat' else 'control']-G[k]))
print('unrelated vs short',boot(G['short']-G['unrelated']))
print('by template');print(np.stack([G[k].reshape(16,30).sum(1) for k in G],axis=1))
json.dump({a:{k:v.tolist() for k,v in h.items()} for a,h in H.items()},open('follow-results.json','w'))
