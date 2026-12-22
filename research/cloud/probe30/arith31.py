from common import *
from fractions import Fraction as F
import ast,operator,collections
R=json.load(open('trace.json'));ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(t):
 if type(t)==ast.Constant:return F(str(t.value))
 return ops[type(t.op)](calc(t.left),calc(t.right))
N=r'\d+(?:\.\d+)?';pat=r'(?<![\w.])('+N+r'(?: *[-+/*] *'+N+r')+) *= *(-?'+N+r')(?![.\d]*\d| *[-+*/=%^])'
def parse(s):
 s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s).replace('−','-').replace('×','*').replace('÷','/').replace('\\times','*').replace('\\div','/').replace('$','');s=re.sub(r'(?<=\d) *x *(?=\d)','*',s)
 for m in re.finditer(pat,s):
  if re.search(r'[-+*/(.\d] *$',s[:m.start()].rstrip(' ')) or re.match(r' *(?:\)|\^|\\frac|\\cdot|\\%)',s[m.end():]):continue
  e,v=m.groups()
  try:g=calc(ast.parse(e,mode='eval').body)
  except (ZeroDivisionError,SyntaxError,KeyError):continue
  if g.denominator!=1 or F(v).denominator!=1:continue
  yield [e,int(g),int(F(v)),len(re.findall('[-+*/]',e))]
L=[]
for k in [26,28,29,25]:
 for a in A[:3]:
  c=collections.Counter()
  for v in R:
   if v[:2]!=[k,a]:continue
   pairs=list(parse(v[-1]));b=set()
   for e,g,y,n in pairs:
    h=min(n,2);c[h]+=1
    if g!=y:c[h+2]+=1;b.add(h);L.append([k,a,v[2],e,g,y,v[4]])
   for h in b:c[h+4]+=1;c[h+6]+=1-v[4]
  print(k,a,*[c[j] for j in range(1,9)])
json.dump(L,open('bad31.json','w'))
