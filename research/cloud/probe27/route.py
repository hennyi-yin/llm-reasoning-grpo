from audit import *
import random
rows=[]
for p in range(384):
 for g in range(2):
  r=D[f'{p}-{g}-00'];q=r['question'];facts=q.split('. ');assert len(facts)==4
  needed=D[f'{p}-{g}-short']['question'].split('. ')[1];idx=1+int(needed==facts[2]);assert needed==facts[idx]
  for k in ['choose','reverse','labeled','oracle']:
   rev=k=='reverse';label=3-idx if rev else idx
   order=[2,1] if rev else [1,2];stem=f'{facts[0]}. Fact 1: {facts[order[0]]}. Fact 2: {facts[order[1]]}.'
   if k in ['choose','reverse']:
    s=stem+f' Target question: {facts[-1]} Which numbered fact is needed alongside the opening sentence to answer the target question? Give the fact number (1 or 2), not the answer to the target question.';a=str(label)
   else:
    s=stem+(' Use the relevant fact.' if k=='labeled' else f' Use fact {label}.')+' '+facts[-1];a=r['gold']
   rows.append(dict(id=f'{p}-{g}-{k}',question=s,gold=a))
random.Random(2703).shuffle(rows);assert len(rows)==3072;z=json.dumps(rows).encode();Path('route.json').write_bytes(z);print(len(rows),hashlib.sha256(z).hexdigest())
