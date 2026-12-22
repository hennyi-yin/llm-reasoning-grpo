from common import *
P=Path('../'+sys.argv[1]+'/evidence/goal/experiment/followup');Z={};R={};H={}
for a in ['direct','old']:
 W={};R[a]={}
 for f in (P/a/'raw').glob('*.json'):
  d=json.load(open(f));u=d['problem'];i=int(u['id'].split('-')[-1]);assert H.setdefault(i,u)==u
  s=d['generation']['text'];R[a][i]=s;g=to_decimal(u['gold']);ok=int(correctness_reward([s],[u['gold']])[0]);z=to_decimal(last_boxed(s));s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s);s=re.sub(r'\\text\{[^{}\d]*\}|\$',' ',s)
  nums=lambda t:re.findall(r'(?<![\d.])\d+(?:\.\d+)?',t)
  before=lambda t:set(map(to_decimal,re.findall(r'=\s*(\d+(?:\.\d+)?)',t)))
  hit=g in set(map(to_decimal,nums(s)));eq=g in before(s);ag=two=False
  for m in re.finditer(r'(?<![.\d])(\d+(?:\.\d+)?)[^\d=+*/\-\n]{0,25}([+-])\s*(\d+(?:\.\d+)?)[^\d=+*/\-\n]{0,25}=\s*(-?\d+(?:\.\d+)?)',s):
   b,op,c,j=m.groups();b,c,j=map(to_decimal,(b,c,j))
   if g in (b,c) and j==z and (b+c if op=='+' else b-c)==z:
    ag=True;two|={b,c}<=before(s[:m.start()])
  W[i]=[ok,not ok and hit,not ok and eq,not ok and ag,not ok and two]
 assert len(W)==1319;Z[a]=np.array([W[i] for i in sorted(W)],int)
for a,b in [('direct','old'),('old','direct')]:
 X=Z[a];print(a,X.sum(0),X[Z[b][:,0]==1].sum(0),sum((X[:,0]==0)&(Z[b][:,0]==1)));print([i for j,i in enumerate(sorted(H)) if X[j,4]])
