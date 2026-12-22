from partial import *
from decimal import Decimal
import base64,zlib
V=json.load(open('scoresP.json'));keys=set(V['base']);assert keys==set(x['id'] for x in Q[:1200]);print({a:len(d) for a,d in V.items()});assert sum(map(len,V.values()))==7710
for j in (0,1):
 for k in ['raw','pad','scope','reference','same','many','one','same1']:
  if k=='reference':s=[f'r{i}-raw' for i in R]
  elif k in K:s=[f'{i}-{k}' for i,*_ in L]
  else:s=[f'p{i}-{h}{int(k in ("one","many"))}' for i in range(120) for h in ([3] if k in ('one','same1') else range(3))]
  s=[i for i in s if i in keys];print(j,k,len(s),*[sum(t[i][j] for i in s) for t in V.values()])
Y=[]
for i,(_,a,b,c,r,h) in enumerate(P):
 z=[]
 for k,(p,m) in enumerate([(a,a*b*r),(b,a*b*r),(b,b*b*r)]):
  u=f'p{i}-{k}0';v=f'p{i}-{k}1'
  if u in keys:z.append([1]+[int(d[u][5]!='NA' and Decimal(d[u][5])==m//p+h) for d in V.values()])
 Y.append(np.sum(z,0) if z else np.zeros(5))
Y=np.array(Y);print('div',Y.sum(0));b=np.random.default_rng(2901).integers(120,size=(10000,120));Z=Y[b].sum(1);print(np.quantile((Z[:,4]-Z[:,3])/Z[:,0],[.025,.975]))
for label,ks in [('main',[i+'-'+k for i,*_ in L for k in K]),('probe',[f'p{i}-{k}{z}' for i in range(120) for k in range(4) for z in [0,1]]),('ref',[f'r{i}-raw' for i in R])]:
 b=np.packbits([int(k in keys) for k in ks]+[d[k][0] if k in d else 0 for d in V.values() for k in ks]).tobytes();print(label,hashlib.sha256(b).hexdigest(),base64.b64encode(zlib.compress(b,9)).decode())
