from stats import *
import collections

def trace(s,n):
 p=s.split('\\boxed')[0].replace('\\times','*').replace('\\div','/').replace('\\cdot','*').replace('×','*').replace('÷','/').replace('−','-').replace('{','').replace('}','').replace('$','')
 p=re.sub(r'(?<=\d),(?=\d{3}\b)','',p);p=re.sub(r'(?<=\d)\s*x\s*(?=\d)','*',p)
 lines=[l for l in p.splitlines() if '=' in l];n=r'(?<![\d.])'+str(n)+r'(?!\d|\.\d)';op=r'\s*[+*/-]\s*';m=r'\d+(?:\.\d+)?'
 return any(re.search(n+op+m+'|'+m+op+n,l.split('=')[0]) for l in lines)
def rates(extra,a):
 t='follow' if extra else 'cases';p=Path('follow' if extra else 'data22');Q=json.load(open(t+'.json'));T={};examples=[]
 for j in range(0,len(Q),120):
  z=json.load(gzip.open(p/f'{a}-{j:03}.json.gz'))['rows']
  for x,q in zip(z,Q[j:j+120],strict=True):
   k=q['kind'];i=S.index(q['source']);n=q['decoy'];s=x['text'];hit=trace(s,n)
   T.setdefault(k,np.zeros(500,int))[i]=int(hit)
   if k in ('count','latecount') and hit and not x['score']:examples.append([q['source'],k,n,q['question'],s])
 if not extra:json.dump(examples,open(a+'-error.json','w'))
 return T
if __name__=='__main__':
 Z=load(sys.argv[1]);X=arr(Z);T={a:rates(False,a) for a in Z}
 for a,u in T.items():
  print(a)
  for k in K:
   x=u[k];w=1-X[a][k];print(k,x.sum(),w@x,(w*X[a]['none'])@x)
 for a,b in [('direct','old'),('base','archive_sft')]:
  if a not in T:continue
  for k,l in [('count','words'),('latecount','latewords')]:
   print(a,k,'extra use',ci(T[b][k]-T[b][l]-T[a][k]+T[a][l]))
