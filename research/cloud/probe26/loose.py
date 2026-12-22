from stats import *
X=arr(load('main'));Q=json.load(open('cases.json'))
for a in A:
 for j in range(0,4000,120):
  for r,x in zip(Q[j:j+120],json.load(gzip.open(f'data22/{a}-{j:03}.json.gz'))['rows'],strict=True):
   t=x['text'].strip();ans=to_decimal(last_boxed(t));k=r['kind'];i=S.index(r['source'])
   if not t or ans is not None or x['stop']!='stop':continue
   line=t.splitlines()[-1];m=re.findall(r'(?<![\d.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',line)
   if len(m)==1 and '=' not in line and to_decimal(m[0])==to_decimal(r['gold']):X[a][k][i]=1
 print(a,[int(X[a][k].sum()) for k in K])
for a,b in [('direct','old'),('base','archive_sft')]:
 G={k:X[a][k]-X[b][k] for k in K};print(a,ci(G['count']-G['words']),ci(G['latecount']-G['latewords']))
