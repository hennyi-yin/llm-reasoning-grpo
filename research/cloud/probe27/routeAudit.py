from stats import *
q=json.load(open('route.json'));assert len(q)==3072 and hashlib.sha256(Path('route.json').read_bytes()).hexdigest()=='9776d5830d4db7dc63461aef2edd03e07965b77131ae13bbb77cb2b7b150468b'
M=json.load(open('out4.json'));T={};F=set();V={};ks=['choose','reverse','labeled','oracle']
for a in A[:2]:
 d={}
 for j in range(0,3072,120):
  z=json.load(gzip.open(f'route/{a}-{j:03}.json.gz'));F.add(z['prompts']);assert z['arm']==a
  for x,r in zip(z['rows'],q[j:j+120],strict=True):
   assert x['id']==r['id'] and int(correctness_reward([x['text']],[r['gold']])[0])==x['score'];v=to_decimal(last_boxed(x['text']));p,g,k=r['id'].split('-');gold=D[p+'-'+g+'-00']['gold'];d[x['id']]=[x['score'],int(v in (1,2)),int(v==to_decimal(gold)),int(v==None),int(x['stop']=='length')]
 assert len(d)==3072 and len(F)==1;V[a]=d;H,_=measure(M[a]);t=T[a]={}
 for k in ks:
  z=np.array([[d[f'{p}-{g}-{k}'] for g in [0,1]] for p in range(384)]);print(a,k,'correct valid12 target missing clip',z.sum((0,1)));t[k]=z[:,:,0]
 t['robust']=t['choose']*t['reverse'];t['short']=H['short'];t['full']=H['00'];print('bothorders',t['robust'].sum(),'bothgoals',t['robust'].prod(1).sum());print('oracle vs labeled',ci(t['oracle']-t['labeled']),'wins losses',sum((t['oracle']>t['labeled']).ravel()),sum((t['oracle']<t['labeled']).ravel()))
 for hit in [0,1]:
  h=t['robust']==hit;print('select',hit,h.sum(),*[t[k][h].sum() for k in ['full','short','labeled','oracle']])
print(F);d,s=T.values();G={k:d[k]-s[k] for k in d}
for k,x in G.items():print(k,ci(x))
print('oracle closes',ci(G['labeled']-G['oracle']));h=d['robust']*s['robust'];print('joint',h.sum(),*[np.sum(h*t[k]) for k in ['full','short','labeled','oracle'] for t in [d,s]])
json.dump(V,open('routescores.json','w'))
