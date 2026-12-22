import ast,csv,json,re,operator,random
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(t,replace):
 if isinstance(t,ast.Constant) and type(t.value) in [float,int]:
  v=F(str(t.value));return replace.get(v,v)
 if type(t) is ast.BinOp:return ops[type(t.op)](calc(t.left,replace),calc(t.right,replace))
 raise ValueError()
def norm(s):
 s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 for k,v in [('×','*'),('÷','/'),('−','-'),('\\times','*'),('\\div','/'),('\\cdot','*'),('$',''),('\\(',' '),('\\)',' '),('\\[',' '),('\\]',' ')]:s=s.replace(k,v)
 return re.sub(r'(?<=\d) *x *(?=\d)','*',s)
num=r'\d+(?:\.\d+)?'
pat=re.compile(r'(?<![\w.])('+num+r'(?: *[-+/*] *'+num+r')+) *= *(-?'+num+r')(?!\d|\.\d| *(?:[-+*/=%^)]|\\%|\\frac))')
def parse(s):
 s=norm(s)
 for m in pat.finditer(s):
  if re.search(r'[-+*/(,\d^] *$',s[:m.start()]):continue
  e,r=m.groups()
  try:t=ast.parse(e,mode='eval').body;g=calc(t,{})
  except (SyntaxError,ValueError,ZeroDivisionError):continue
  if g.denominator==1:yield e,t,g,F(r)
def replay(s,q,pred):
 pairs=list(parse(s));seen=set(F(x) for x in re.findall(num,norm(q)));rep={};bad=[];end=pred;prop=pred
 for e,t,g,r in pairs:
  try:v=calc(t,rep)
  except ZeroDivisionError:v=g
  if g!=r:bad.append(f'{e}={r} [{g}]')
  if r not in seen and v!=r:rep[r]=v
  else:rep.pop(r,None)
  seen.add(r)
 if pairs and pairs[-1][-1]==pred:end,prop=g,v
 return len(pairs),bad,end,prop
assert replay('7 * 8 = 55. 55 + 4 = 59.','7 8 4',F(59))[3]==60
assert not list(parse('90 - 10 = 80 / 2'))
assert replay('12 / 2 + 4 = 12','',F(12))[2]==10
Q=list(map(json.loads,open('test.jsonl')))
D={(r['arm'],int(r['id'])):r for r in csv.DictReader(open('official31.csv'))}
P={(r['arm'],int(r['id'][5:])):r for r in csv.DictReader(open('../../probe/test.csv'))}
out=[]
for arm,i,c,t,l,s in json.load(open('../../probe/test.json')):
 j=int(i[5:]);key=(arm,j)
 if key not in D:continue
 assert c==int(D[key]['correct'])==int(P[key]['strict'])
 try:pred=F(P[key]['answer'])
 except (ValueError,ZeroDivisionError):pred=None
 g=F(D[key]['gold']);n,b,end,prop=replay(s.split('\\boxed')[0],Q[j]['question'],pred)
 out.append(dict(arm=arm,id=j,correct=c,parsed=int(n>0),err=int(bool(b)),fix=int(not c and end!=pred and end==g),harm=int(c and end!=pred),propfix=int(not c and prop!=pred and prop==g),propharm=int(c and prop!=pred),bad='; '.join(b)))
with open('replay32.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for a in ['ablation','grpo','sft','base']:
 h=[x for x in out if x['arm']==a];assert len(h)==1319
 print(a,*[sum(x[k] for x in h) for k in ['parsed','err','fix','harm','propfix','propharm']],sum(x['err'] and not x['correct'] for x in h))
 print([(x['id'],x['bad'][:50]) for x in h if x['propfix'] or x['propharm']][:16])
