import json,random,hashlib,re
from pathlib import Path
refs=sorted(json.load(open('../mechanism24/dev22.json')),key=lambda r:r['id']);assert len(refs)==500
rng=random.Random(2504);rows=[];add=[];positions=[]
for r in refs:
 key=r['id'];q=r['question'];g=r['answer'].split('####')[-1].strip();assert g==str(r['gold'])
 banned=set(int(x) for x in re.findall(r'\d+', (q+' '+r['answer']).replace(',','')))
 x=rng.choice([i for i in range(11,99) if i not in banned and str(i) not in q+r['answer']])
 ends=list(re.finditer(r'(?<=[.!?])\s+(?=[A-Z])',q));idx=ends[-1].end() if ends else 0
 positions.append(idx>0)
 for k,extra in [('none',''),('words','A separate archive vault contains some lithographs.'),('count',f'A separate archive vault contains {x} lithographs.'),('code',f'A separate archive vault labeled {x} contains lithographs.')]:
  text=extra+'\n'+q if extra else q
  a=dict(id=key+'-'+k,source=key,kind=k,question=text,gold=g,decoy=x);rows.append(a)
  new='repeat' if not extra else 'late'+k
  add.append(dict(a,id=key+'-'+new,kind=new,question=q[:idx]+extra+'\n'+q[idx:] if extra else q))
rng.shuffle(rows);b=json.dumps(rows,ensure_ascii=False,indent=1).encode();print(len(rows),hashlib.sha256(b).hexdigest(),sum(positions),[r['id'] for r in rows[:5]])
assert hashlib.sha256(b).hexdigest()=='b7bbb4ff757ecad64c4fd4a227b3f3d6c787ac96b11ed58e4e5cfaa0dbfd6255'
rows+=add;random.Random(2601).shuffle(rows);assert len(set(r['id'] for r in rows))==4000
b=json.dumps(rows,ensure_ascii=False).encode();Path('cases.json').write_bytes(b);print(hashlib.sha256(b).hexdigest())
