from check32 import *
import ast
p=Path('../probe25');q=json.load(open(p/'corrected.json'));U=[r for r in q if r['kind']=='math'];assert len(U)==600
G={}
for r in U:
 e=r['question'].split('value of ')[1].rstrip('?');t=ast.parse(e,mode='eval').body
 div=[n for n in ast.walk(t) if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div)]
 g='dep' if any(isinstance(c,ast.BinOp) for n in div for c in (n.left,n.right)) else 'simple' if div else 'none';G.setdefault(g,[]).append(r)
for a in A:
 d={x['id']:x for f in (p/'data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']}
 for g,L in G.items():
  z=[d[r['id']] for r in L];assert all(x['score']==int(correctness_reward([x['text']],[str(r['gold'])])[0]) for x,r in zip(z,L));print(a,g,len(z),sum(x['score'] for x in z),sum(x['text'].startswith('First divide') for x in z),sum(d[str(r['p'])+'-none']['score'] for r in L))
  if g=='dep':print([(f,sum(d[r['id']]['score'] for r in L if r['family']==f)) for f in sorted(set(r['family'] for r in L))])
