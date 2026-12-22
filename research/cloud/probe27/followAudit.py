from stats import *
q=json.load(open('follow.json'));assert len(q)==384 and hashlib.sha256(Path('follow.json').read_bytes()).hexdigest()=='3f894184c8ba617c5b3862d7623a31c0cf6a40448223211f6d6516e31990461f'
ix=sorted(set(int(r['id'].split('-')[0]) for r in q));assert len(ix)==32
T={};F=set();V={};M=json.load(open('out4.json'))
for a in A[:2]:
 d={}
 for j in range(0,384,120):
  z=json.load(gzip.open(f'follow/{a}-{j:03}.json.gz'));F.add(z['prompts']);assert z['arm']==a
  for x,r in zip(z['rows'],q[j:j+120],strict=True):
   assert x['id']==r['id'] and int(correctness_reward([x['text']],[r['gold']])[0])==x['score'];v=to_decimal(last_boxed(x['text']));d[x['id']]=(x['score'],str(v.normalize()) if v!=None else 'NA')
 assert len(d)==384 and len(F)==1;V[a]=d
 for k in ['raw','goal','plan']:
  y=np.array([[d[f'{i}-{e}-{g}-{k}'][0] for e in range(2) for g in range(2)] for i in ix]);v=np.array([[d[f'{i}-{e}-{g}-{k}'][1] for e in range(2) for g in range(2)] for i in ix]);valid=(v!='NA').all(1)
  T[a,k]=np.column_stack([y,y.min(1),y[:,0]*y[:,2],y[:,1]*y[:,3],(v[:,1]!=v[:,3])*valid,(v[:,0]==v[:,2])*valid,(v[:,0]==v[:,1])*valid]);print(a,k,'orig alt orig2 alt2 all relevant invariant invflip stuck same',T[a,k].sum(0),'missing',sum(~valid),'repeat flips',sum(M[a][S[i]+'-'+k][0]!=y[t,0] for t,i in enumerate(ix)))
print(F);rng=np.random.default_rng(2702);I=rng.integers(32,size=(10000,32));g=T['direct','raw']-T['old','raw'];print('raw ci',np.round(100*np.quantile(g[I].mean(1),[.025,.975],axis=0),1));json.dump(V,open('paired.json','w'))
