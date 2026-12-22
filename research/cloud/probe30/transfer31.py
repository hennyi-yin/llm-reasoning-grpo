from common import *
from decimal import Decimal as F
from collections import Counter
R=json.load(open('trace.json'));dev={r['id']+'-none':r for r in json.load(open('../mechanism24/dev22.json'))}
def norm(s):return re.sub(r'(?<=\d),(?=\d)','',s).replace('−','-')
def nums(s):return [F(n) for n in re.findall(r'(?<![.\d])\d+(?:\.\d+)?(?!\d|\.\d)',norm(s))]
pat=r'(?<![.\d])\d+(?:\.\d+)?(?!\d|\.\d)'
p=Path('../probe25');Q=json.load(open(p/'corrected.json'));assert hashlib.sha256((p/'corrected.json').read_bytes()).hexdigest()=='aed1717e2cfbdf3e7f2ceff646e69a361171ed2619a1267c869e5bc7e5744b4a'
Z={};K=['none','sub','neutral','role','named','math']
for a in A[:3]:
 D={x['id']:x for f in (p/'data22').glob(a+'-*.json.gz') for x in json.load(gzip.open(f))['rows']};assert len(D)==5400
 Z[a]={};
 for r in Q:
  i=r['p'];k=r['kind'];x=D[r['id']];z=Z[a].setdefault(i,{});z[k]=int(correctness_reward([x['text']],[str(r['gold'])])[0]);
  if k=='none':z['mid']=int(F(r['mid']) in nums(x['text'].split('\\boxed')[0]));z['end']=int(to_decimal(last_boxed(x['text']))==F(r['mid']));z['fam']=r['family']
I=sorted(Z[A[0]]);assert len(I)==600
for label,J in [('all',I),('sub',[i for i in I if all(Z[a][i]['sub'] for a in A[:2])]),('submath',[i for i in I if all(Z[a][i]['sub'] and Z[a][i]['math'] for a in A[:2])])]:
 print(label,len(J))
 for a in A[:3]:print(a,*[sum(Z[a][i][k] for i in J) for k in K+['mid','end']])
 for a,b in [A[:2],A[:2][::-1]]:
  L=[Z[b][i] for i in J if Z[a][i]['none'] and not Z[b][i]['none']];print('loss',b,len(L),*[sum(y[k] for y in L) for k in ['mid','end','named']])
json.dump(Z,open('transfer31.json','w'))