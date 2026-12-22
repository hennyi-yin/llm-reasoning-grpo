import re,json,gzip,sys,numpy as np
from pathlib import Path
from judge.src.extract import last_boxed,to_decimal
Q={r['id']:r for r in json.load(open('corrected.json'))};Z={};B=np.random.default_rng(2501).integers(20,size=(10000,20))
def ci(x):
 f=x.reshape(20,30).mean(1);return np.round(100*np.r_[x.mean(),np.quantile(f[B].mean(1),[.025,.975])],2).tolist()
def rhs(s):
 s=s.split('\\boxed')[0].replace('{','').replace('}','').replace('\\,','').replace('$','').replace('\\(','').replace('\\[','')
 return [float(t.replace(',','')) for t in re.findall(r'=\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d.]\d)(?!\d)(?!\s*[/+*\-]|\s*\\(?:times|div|cdot))',s)]
for a in sys.argv[1:]:
 D={x['id']:x['text'] for f in Path('data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']};assert len(D)==5400
 for k in ('none','sub','role','math'):
  v=[];ids=[]
  for p in range(600):
   i=f'{p}-{k}';r=Q[i];s=D[i];m=r['mid'];g=int(r['gold']);z=rhs(s);ans=to_decimal(last_boxed(s));w=ans!=g
   v.append([w,w and m not in z,w and m in z,w and g in z,w and g in z[:-1],w and z and z[-1]==ans and g in z[:-1] if z else False,m in z,ans==m])
   if v[-1][5]:ids.append(p)
  x=Z[a,k]=np.array(v,dtype=int);print(a,k,x.sum(0),ids[:8])
for a,b in [('old','direct'),('archive_sft','base')]:
 if (b,'none') not in Z:continue
 for k in ('none','sub','role','math'):
  print(a,k,[ci(t) for t in (Z[a,k]-Z[b,k]).T])
