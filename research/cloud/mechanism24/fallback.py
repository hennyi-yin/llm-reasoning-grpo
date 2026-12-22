from audit import *
def recover(s):
 if s[4]!=None:return number(s[4])
 if s[3]!='stop' or not s[5].strip():return None
 line=s[5].strip().splitlines()[-1]
 # Conservative alternative judge, one numeric literal in final nonblank line.
 vals=re.findall(r'(?<![\d.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',line)
 if len(vals)!=1 or re.search(r'\d\s*[/^]|[/^]\s*\d',line):return None
 return number(vals[0])
L={}
for a in P:
 rows=sum((json.load(gzip.open(root/f'{a}-{i:03}.json.gz'))['rows'] for i in range(0,500,50)),[])
 vals=[[recover(s) for s in r['samples']] for r in rows]
 hits=np.array([[int(k!=None and abs(k-number(r['gold']))<Decimal('1e-6')) for k in v] for v,r in zip(vals,rows)])
 assert np.all(hits>=P[a]);L[a]=hits
 print('single final',a,'read',sum(x!=None for v in vals for x in v),'correct',hits.sum(),'all missed',sum(hits.sum(1)==0))
for a,b in [('base','archive_sft'),('direct','old')]:
 if b not in L:continue
 x,y=L[a],L[b];n=np.zeros(500);d=n.copy()
 for j in [0,1]:
  both=(x[:,j::2].sum(1)>0)&(y[:,j::2].sum(1)>0)
  n+=both*(x[:,1-j::2]-y[:,1-j::2]).mean(1)/2;d+=both/2
 print(a,b,'final line gap',ci((x-y).mean(1)),'shared contribution',ci(n),'n',d.sum())
