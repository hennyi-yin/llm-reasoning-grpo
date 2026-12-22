import csv,json,re
from fractions import Fraction
from itertools import permutations
from collections import Counter
from pathlib import Path
from score import np,compare
root=Path('gcp-results')
q=json.load(open('svamp.json'))
a=list(csv.DictReader(open(root/'svamp_patterns.csv')))
v=list(csv.DictReader(open(root/'svamp_recovery.csv')))
def nums(s):return set(map(Fraction,re.findall(r'\d+(?:\.\d+)?',s.replace(',',''))))
names=['base_greedy','sft_greedy','main','removed','direct','added']
def calc(x,y,op):
    if op=='+':return x+y
    if op=='-':return x-y
    if op=='*':return x*y
    if op=='/' and y:return x/y
rows=[]
for d,x,r in zip(q,a,v,strict=True):
    assert x['id']==r['id']==d['ID']
    if x['ops']!='1' or x['missing']=='1':continue
    op=re.search('[+*/-]',d['Equation'])[0]
    used=nums(d['Equation'])
    allvals=nums(d['Body']+' '+d['Question'])
    if len(used)!=2:continue
    gold=Fraction(str(d['Answer']))
    args=re.findall(r'\d+(?:\.\d+)?',d['Equation'])
    assert calc(*map(Fraction,args),op)==gold
    extra=allvals-used
    targets={calc(i,j,op) for i,j in permutations(allvals,2) if i in extra or j in extra}-{None,gold}
    targets-= {calc(i,j,other) for i,j in permutations(used,2) for other in '+-*/'}
    z=dict(id=x['id'],op=op,n_extra=len(extra),n_targets=len(targets),valid=x['valid'])
    for m in names:
        ans=r['value_'+m]
        z[m]='missing' if not ans else 'correct' if Fraction(ans)==gold else 'alt_pair' if Fraction(ans) in targets else 'other'
    rows.append(z)
with open(root/'operand_matches.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
out={}
for label,group in [('none',[r for r in rows if not r['n_extra']]),('some',[r for r in rows if r['n_extra']]),('some_valid',[r for r in rows if r['n_extra'] and r['valid']=='1']),('single_extra',[r for r in rows if r['n_extra']==1])]:
    out[label]={m:Counter(r[m] for r in group) for m in names}
    for m1,m2 in [('main','direct'),('main','removed'),('added','direct'),('sft_greedy','base_greedy')]:
        out[label][m1+'-'+m2]=compare(*[np.array([int(r[m]=='alt_pair') for r in group]) for m in [m1,m2]])
    print(label,len(group),[out[label][m]['alt_pair'] for m in names],out[label]['main-direct'])
(root/'operands.json').write_text(json.dumps(out,indent=2))
