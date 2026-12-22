"""Re-evaluate alternate SVAMP questions on the current item's numbers."""
from collections import defaultdict,Counter
from decimal import Decimal
from pathlib import Path
import csv,json,re,operator,random
root=Path('gcp-results')
data=json.load(open('svamp.json'))
out=list(csv.DictReader(open(root/'svamp_recovery.csv')))
assert [r['ID'] for r in data]==[r['id'] for r in out]
arms=list(out[0])[1:7]
number=r'\d+(?:\.\d+)?'
ops={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.truediv}
def calc(ns,rule):
    op,i,j=rule
    if op=='/' and not ns[j]:return None
    return ops[op](ns[i],ns[j])
groups=defaultdict(list)
for i,r in enumerate(data):
    ns=list(map(Decimal,re.findall(number,r['Body'])))
    if len(ns)!=len(set(ns)) or re.search(number,r['Question']):continue
    eq=r['Equation'].replace(' ','')
    m=re.fullmatch(r'\(('+number+r')([-+*/])('+number+r')\)',eq)
    if not m:continue
    a,op,b=m.groups()
    if Decimal(a) not in ns or Decimal(b) not in ns:continue
    rule=op,ns.index(Decimal(a)),ns.index(Decimal(b))
    if calc(ns,rule)!=Decimal(str(r['Answer'])):continue
    groups[re.sub(number,'#',r['Body'].lower())].append((i,ns,rule))
rows=[]
for k,g in groups.items():
    for i,ns,rule in g:
        gold=calc(ns,rule)
        others={calc(ns,r) for j,_,r in g if data[j]['Question']!=data[i]['Question'] and set(r[1:])!=set(rule[1:]) and r[0]==rule[0]}
        others={v for v in others if v is not None and v!=gold and v>=0 and int(v)==v}
        if len(others)!=1:continue
        alt=others.pop()
        record=dict(template=k,id=data[i]['ID'],gold=str(gold),alternate=str(alt))
        for a in arms:
            p=out[i]['value_'+a]
            record[a]='missing' if not p else 'gold' if Decimal(p)==gold else 'alternate' if Decimal(p)==alt else 'other'
        rows.append(record)
print(len(rows),len(set(r['template'] for r in rows)))
for a in arms:print(a,Counter(r[a] for r in rows))
if rows:
    with open(root/'siblings.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
for r in [r for r in rows if r['main']=='alternate' and r['direct']=='gold'][:2]:
    print(r,data[next(i for i,x in enumerate(out) if x['id']==r['id'])])
