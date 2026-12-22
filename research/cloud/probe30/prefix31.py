from common import *
from decimal import Decimal as F
from collections import Counter
R=json.load(open('trace.json'));dev={r['id']+'-none':r for r in json.load(open('../mechanism24/dev22.json'))}
def norm(s):return re.sub(r'(?<=\d),(?=\d)','',s).replace('−','-')
def nums(s):return [F(n) for n in re.findall(r'(?<![.\d])\d+(?:\.\d+)?(?!\d|\.\d)',norm(s))]
pat=r'(?<![.\d])\d+(?:\.\d+)?(?!\d|\.\d)'
for k in [30,28,26,29,25]:
 for a in A[:3]:
  c=Counter();d=Counter()
  for u in R:
   if u[:2]!=[k,a]:continue
   _,_,i,g,ok,hit,eq=u[:7];q,s=u[-2:];g=F(g);inp=nums(q);t=norm(s.split('\\boxed')[0]);v=to_decimal(last_boxed(s));pairs=re.findall(r'=\s*\$?\s*('+pat+r')(?!\s*(?:[+*/×÷-]|\\times|\\div|=|%))',t)
   if pairs:
    y=F(pairs[0]);c['gain']+=int(y==g and not ok);c['loss']+=int(y!=g and ok)
    if len(inp)==2 and len(set(inp))==2 and all(x in nums(t.split('=')[0]) for x in inp):c['g2']+=int(y==g and not ok);c['l2']+=int(y!=g and ok)
   if k==26:
    r=dev[i];assert q==r['question'] and g==F(str(r['gold']).replace(',',''));m=[z for b in re.findall(r'<<[^<>]+=([^<>]+)>>',r['answer']) for z in nums(b) if z>=2 and z not in inp+[g]];M=set(m);T=set(nums(t));
    if not ok:d['hit' if hit else 'noRef' if not M else 'all' if M<=T else 'partial' if M&T else 'none']+=1;d['endmid']+=int(v in M)
  print(k,a,*[c[ix] for ix in ['gain','loss','g2','l2']],dict(d))
