"""Run with a JSON map arm -> case id -> 0/1 or [strict, ...]."""
import sys,random,json,hashlib
from pathlib import Path
def read(f,h):
 b=Path(f).read_bytes()
 assert hashlib.sha256(b).hexdigest()==h
 return json.loads(b)
Q=read('cases32.json','14ea3665a9c05c763c5685158e21fa77d4022df448e8a085f09aecdb4cff5dbb')
M=read('meta32.json','bbea77d83d4c2524a9100a78c5744ddf1fbc4e114c939f8745a4d52a99e39200')
def report(T):
 A=['direct','old'];I=list(M)
 for a in A:assert set(T[a])=={x['id'] for x in Q}
 def y(a,i,k):
  v=T[a][i+'_'+k];v=v[0] if isinstance(v,list) else v
  assert v in (0,1)
  return v
 def gap(i,k):return y('direct',i,k)-y('old',i,k)
 def ci(v):
  rng=random.Random(3201);n=len(v);b=sorted(sum(rng.choices(v,k=n))/n for _ in range(10000))
  return [round(x*100,2) for x in (sum(v)/n,b[249],b[9749])]
 raw=sum(gap(i,'raw') for i in I)
 for k in 'raw repeat sub control role num named math tail step'.split():
  print(k,[sum(y(a,i,k) for i in I) for a in A],ci([gap(i,k) for i in I]))
 for k,b in [('named','num'),('role','control'),('named','raw')]:
  v=[gap(i,b)-gap(i,k) for i in I];change=ci(v)
  print(k,b,change)
  for a in A:
   u=[y(a,i,k)-y(a,i,b) for i in I];print(a,'gains losses',u.count(1),u.count(-1))
  if k=='named' and b=='num':
   print('primary', raw>0 and sum(v)*2>=raw and change[1]>0 and sum(y('old',i,k)-y('old',i,j) for i in I for j in ['num'])>0 and sum(y('old',i,k)-y('old',i,'raw') for i in I)>0)
   print('leave each family out',[(f,sum(w for i,w in zip(I,v) if M[i][0]!=f)) for f in sorted({M[i][0] for i in I})])
 for ks in [('sub',),('sub','tail'),('sub','math')]:
  J=[i for i in I if all(y(a,i,k) for a in A for k in ks)]
  print(ks,len(J),[sum(y(a,i,'raw') for i in J) for a in A])
if __name__=='__main__':report(json.load(open(sys.argv[1])))
