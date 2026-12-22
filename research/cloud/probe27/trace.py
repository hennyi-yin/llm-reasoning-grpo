import re
from decimal import Decimal
import ast,operator
from fractions import Fraction
ops2={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(t):
 if isinstance(t,ast.Constant) and isinstance(t.value,int):return Fraction(t.value)
 return ops2[type(t.op)](calc(t.left),calc(t.right))
def trace(s,target):
 s=re.sub(r'\\times|\\cdot|\\div|[×÷xX]',lambda m:'/' if m.group() in ('÷',r'\div') else '*',re.sub(r'(?<=\d),(?=\d{3}\b)','',s))
 vals={};last=None
 for e,o in re.findall(r'(?<![\d.])(\d+(?:[ \t]*[-+*/][ \t]*\d+)+)[ \t]*=[ \t]*(\d+)(?!\d|\.\d)',s):
  last=None
  try:
   if calc(ast.parse(e,mode='eval').body)!=int(o):continue
  except Exception:continue
  ns=set(map(int,re.findall(r'\d+',e)));z=set(ns)
  for n in ns:z.update(vals.get(n,()))
  vals[int(o)]=z;last=int(o)
 return vals[last] if last!=None and target!='NA' and Decimal(target)==last else set()
