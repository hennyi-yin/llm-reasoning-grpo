from common import *
from decimal import Decimal as F
import csv
sets={30:r'.*_raw',28:r'.*-raw',26:r'.*-none',29:r'r\d+-raw',25:r'.*-none'}
num=r'(?<![\d.])[-+]?\d+(?:\.\d+)?(?!\d|\.\d)'
def norm(s):return re.sub(r'(?<=\d),(?=\d)','',s).replace('−','-')
rows=[]
for k,pat in sets.items():
 p=Path('../probe'+str(k));cases=json.load(open(p/'cases.json'));q={r['id']:r for r in cases if re.fullmatch(pat,r['id'])};print(k,len(q));H=set()
 for a in A[:3 if k==29 else 4]:
  d={}
  for f in (p/'data22').glob(a+'-*.json.gz'):
   z=json.load(gzip.open(f));H.add(z['prompts']);assert z['arm']==a
   for x in z['rows']:
    if x['id'] in q:assert x['id'] not in d;d[x['id']]=x
  assert len(d)==len(q),(a,len(d));cnt=np.zeros(9,int)
  for i,r in sorted(q.items()):
   x=d[i];s=norm(x['text']);g=F(str(r['gold']).replace(',',''));correct=int(x['score']);assert int(correctness_reward([x['text']],[str(r['gold'])])[0])==correct
   pre=s.split('The final answer is')[0].split('\\boxed')[0];anywhere=any(F(v)==g for v in re.findall(num,s));eqs=[F(v) for v in re.findall(r'=\s*\$?\s*('+num+')',pre)];inp=any(F(v)==g for v in re.findall(num,norm(r['question'])));boxed=to_decimal(last_boxed(x['text'])) is not None
   first=eqs[0]==g if eqs else correct;flags=list(map(int,[correct,not correct and anywhere,not correct and g in eqs,not correct and g in eqs and not inp,not correct and g in eqs and boxed and x['stop']=='stop',not correct and first,correct and not first,not boxed,x['stop']=='length']));cnt+=flags
   rows.append([k,a,i,str(g),*flags,r['question'],x['text']])
  print(a,*cnt)
 assert len(H)==1
json.dump(rows,open('trace.json','w'))
