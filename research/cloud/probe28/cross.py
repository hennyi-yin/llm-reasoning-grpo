from stats28 import *
R=json.load(open('../mechanism24/dev22.json'));V=json.load(open('../probe27/out4.json'));ref={x['question']:x['answer'] for x in map(json.loads,open('train.jsonl'))};assert len(R)==500
N=np.array([len(re.findall(r'[-+*/]',' '.join(v.split('=')[0] for v in re.findall('<<([^<>]+)>>',ref[x['question']] ))) ) for x in R]);print('n0',sum(N==0));I=np.random.default_rng(2801).integers(500,size=(10000,500))
for j in (0,4):
 t=np.array([[V[a][x['id']+'-raw'][j] for a in A] for x in R]);
 for h in [N<=2,N>2,N==3,N==4,N>=5]:print(h.sum(),t[h].sum(0))
 for a,b in [(0,1),(2,3)]:
  y=(t[:,a]-t[:,b])[I];h=N[I]>2;z=(y*h).sum(1)/h.sum(1)-(y*~h).sum(1)/(~h).sum(1);print(np.round(100*np.quantile(z,[.025,.5,.975]),1))
g=M['direct'][:,0]-M['old'][:,0];dep=np.array([len(re.findall(r'[-+*/]',l[4]))>2 for l in L]);
for f in [lambda l:re.sub(r'[.0-9 ]','',l[4]),lambda l:l[-1]]:
 keys=sorted(set(map(f,L)));G=np.array([[sum(g[j] for j,l in enumerate(L) if f(l)==k and dep[j]==h) for h in (0,1)]+[sum(1 for j,l in enumerate(L) if f(l)==k and dep[j]==h) for h in (0,1)] for k in keys]);b=np.random.default_rng(2801).integers(len(G),size=(10000,len(G)));x,y,p,q=G[b].sum(1).T;print('cluster',len(keys),np.nanquantile(y/q-x/p,[.025,.975]));print(sorted(zip(keys,G.tolist()),key=lambda t:-t[1][1])[:6])