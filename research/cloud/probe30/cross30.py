from common import *
import ast,operator,os
from fractions import Fraction as F
os.chdir('../probe28');import audit28 as au
from collections import Counter
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(t):
 if isinstance(t,ast.Constant):return F(str(t.value))
 return ops[type(t.op)](calc(t.left),calc(t.right))
def variants(f,g):
 t=ast.parse(f,mode='eval').body;assert calc(t)==F(g);v=set();skip=set();n=0
 for b in ast.walk(t):
  if not isinstance(b,ast.BinOp):continue
  n+=1;o=b.op
  for a in ops:
   if type(o)==a:continue
   b.op=a()
   try:v.add(calc(t))
   except ZeroDivisionError:pass
  b.op=o
  for part in [b.left,b.right]:
   d=b.__dict__;b.__dict__=part.__dict__;cl=b.__class__;b.__class__=part.__class__
   try:skip.add(calc(t))
   except ZeroDivisionError:pass
   b.__class__=cl;b.__dict__=d
 return v,skip,n
for a in ['direct','old','archive_sft','base']:
 d,_=au.read(a);c=Counter();examples=[]
 for i,q,g,e,f,s in au.L:
  try:v,skip,n=variants(f,g)
  except (SyntaxError,AssertionError,AttributeError,KeyError,ValueError):continue
  if n<2:continue
  c['N']+=1;x=d[i+'-raw'];z=to_decimal(last_boxed(x['text']))
  if x['score']:c['right']+=1;continue
  if z is None:c['NA']+=1;continue
  z=F(z);c['both' if z in v&skip else 'op' if z in v else 'omit' if z in skip else 'other']+=1
  if z in v-skip:examples.append(i[-4:])
 print(a,c,examples)
