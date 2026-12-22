from stats28 import *
import ast,operator
from fractions import Fraction
from collections import Counter
def calc(t):
 if isinstance(t,ast.Constant):return Fraction(t.value)
 return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(t.op)](calc(t.left),calc(t.right))
def val(e):return calc(ast.parse(e,mode='eval').body)
Y={}
for a in A:
 d,_=read(a);Y[a]=[]
 for j,(i,q,g,e,f,src) in enumerate(L):
  s=d[i+'-raw']['text'].replace(',','');s=re.sub(r'\\times|\\cdot|[x×]','*',s).replace('\\div','/').replace('÷','/');s=re.sub(r'\s+','',s)
  h=False;wrong=False
  for l,r in re.findall(r'(?<![.\d+*/-])(\d+(?:[+*/-]\d+){2,})=(\d+)(?!\d|\.\d|[-+*/])',s):
   try:
    if val(l)!=int(g) or sorted(re.findall(r'\d+',l))!=sorted(re.findall(r'\d+',f)):continue
   except Exception:continue
   h=True;wrong|=int(r)!=int(g)
  if wrong:print(a,i,f,g,s[:88])
  Y[a].append([h,wrong,h and not M[a][j,0]])
 Y[a]=np.array(Y[a],int);print('SUM',a,Y[a].sum(0))
for a,b in [('old','direct'),('archive_sft','base')]:
 print(a,[ci(z) for z in (Y[a]-Y[b]).T])