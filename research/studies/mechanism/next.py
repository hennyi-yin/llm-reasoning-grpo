from trace23 import *
from fractions import Fraction
import operator,hashlib
ops={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.truediv}
cases=[]
for key,r in sorted(D.items()):
 if not key.startswith('train-') or key in skip:continue
 q=r['q'];a=r['a'];g=a.split('####')[-1].strip().replace(',','')
 steps=re.findall(r'<<([^<>]+)>>',a)
 if len(steps)<2 or not g.isdigit() or int(g)<10 or int(g) in nums(q):continue
 f=re.fullmatch(r'(\d+)([-+*/])(\d+)=(\d+)',steps[0].replace(' ','').replace(',',''))
 if not f:continue
 x,op,y,z=f.groups()
 if not {int(x),int(y)}<=set(nums(q)) or int(z)<10 or int(z) in nums(q) or int(z)==int(g):continue
 if not int(y) or ops[op](Fraction(x),Fraction(y))!=int(z):continue
 if not any(int(z) in nums(s.split('=')[0]) for s in steps[1:]):continue
 e=f'{x} {op} {y}'
 cues=dict(none='',neutral='First step: find an intermediate quantity.',expression=f'First step: {e} = ?.',result=f'First step: ? = {z}.',both=f'First step: {e} = {z}.')
 assert all(int(g) not in nums(s) for s in cues.values())
 cases.append(dict(id=key,question=q,gold=g,cues=cues))
assert len({c['question'] for c in cases})==len(cases)>0
b=json.dumps(cases,ensure_ascii=False,indent=1).encode()
Path('next-dev.json').write_bytes(b)
print(len(cases),hashlib.sha256(b).hexdigest(),Counter(c['cues']['expression'].split()[3] for c in cases))
for model in "sdg":
 print(model,sum(D[c["id"]][model][0] for c in cases))

