"""Build natural-question controls without reading any model predictions."""
from pathlib import Path
import hashlib,json,random,re
root=Path(__file__).resolve().parent
rng=random.Random(2504)
rows=[]
for key,r in sorted(json.loads((root/'data.json').read_text()).items()):
 if not key.startswith('train-'):continue
 q=r['q'];g=r['a'].split('####')[-1].strip()
 banned=set(int(x) for x in re.findall(r'\d+', (q+' '+r['a']).replace(',','')))
 x=rng.choice([i for i in range(11,99) if i not in banned and str(i) not in q+r['a']])
 for k,extra in [('none',''),('words','A separate archive vault contains some lithographs.'),('count',f'A separate archive vault contains {x} lithographs.'),('code',f'A separate archive vault labeled {x} contains lithographs.')]:
  text=extra+'\n'+q if extra else q
  assert text.endswith(q) and (str(x) in text)==(k in ('count','code'))
  rows.append(dict(id=key+'-'+k,source=key,kind=k,question=text,gold=g,decoy=x))
assert len(rows)==len(set(x['question'] for x in rows))==2000
conflicts=[r['id'] for r in rows if r['kind']=='none' and re.search(r'\b(?:archive|vault|lithograph)s?\b',r['question'],re.I)]
assert not conflicts,conflicts
rng.shuffle(rows)
b=json.dumps(rows,ensure_ascii=False,indent=1).encode()
(root/'natural25.json').write_bytes(b)
print(len(rows),hashlib.sha256(b).hexdigest(),conflicts)


