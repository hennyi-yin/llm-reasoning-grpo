exec(open('rhs.py').read().split('for a in sys.argv')[0])
for a in sys.argv[1:]:
 D={x['id']:x['text'] for f in Path('data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']};assert len(D)==5400;V=[]
 for f in [0,1,4,6,7,10,13,15]:
  T=[]
  for p in range(f*30,f*30+30):
   u,v=[f'{p}-{k}' for k in ('none','sub')];assert Q[u]['gold']!=Q[v]['gold']
   assert re.findall(r'\d+',Q[u]['question'])==re.findall(r'\d+',Q[v]['question'])
   x,y=D[u],D[v];m,n=[to_decimal(last_boxed(t)) for t in [x,y]];g,h=int(Q[u]['gold']),int(Q[v]['gold']);T.append([m==g,n==h,m==g and n==h,m==n and m!=None,x==y,n==g,m==h,h in rhs(y) and n==g])
  print(a,f,np.sum(T,0));V+=T
 print(a,'total',np.sum(V,0));np.save(a+'-invar.npy',np.array(V,int))
if 'direct' in sys.argv and 'old' in sys.argv:
 X=np.load('old-invar.npy')-np.load('direct-invar.npy');f=X.reshape(8,30,-1).mean(1);J=np.random.default_rng(2503).integers(8,size=(10000,8));print(np.round(100*np.quantile(f[J].mean(1),[.025,.975],axis=0),2))
