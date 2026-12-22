import re,json,collections,hashlib,itertools
from pathlib import Path
D={x['id']:x for x in json.load(open('cases.json'))};assert len(D)==1440
assert hashlib.sha256(Path('cases.json').read_bytes()).hexdigest()=='7f8318fadc16f33244e762ddf2c0a0ac13c729ca5f523d7f856b32a3796c1fad'
for p in range(240):
 for swap in [0,1]:
  get=lambda key:D[f'{p}-{swap}-{key}']
  q=get('pair'); pair=q['question'];s=get('single')['question']; expr=get('expr')['question']
  a,b,t=pair.split('. ',2); target=[a,b][p%2];name=target.split()[0]
  assert target+'. '+t==s and name in t and [b,a][p%2].split()[0] not in t.split()
  assert q['gold']==get('single')['gold']==get('expr')['gold']
  assert q['family']==p//40 and q['target']==p%2
  v=int(re.search(r'\d+',target)[0]);params=list(map(int,re.findall(r'\d+',t)));k=params[0];h=params[-1]
  expect=[k*v,v*k+h,v*k-h,2*v-2*k,v*2+k,h*(v+k)][p//40];assert int(q['gold'])==expect,(q,expect)
  if not swap:
   paired=D[f'{p}-1-pair'];assert q['gold']!=paired['gold'] and sorted(pair.split())==sorted(paired['question'].split())
print('verified',len(D),'cases',len(set(q['question'] for q in D.values() if q['kind']=='pair')),'unique full prompts')
