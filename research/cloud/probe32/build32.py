import ast,operator,json,zipfile,random,hashlib,re
from fractions import Fraction as F
from pathlib import Path
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(t,m):
 if type(t)==ast.Constant:return F(t.value)
 if type(t)==ast.Name and t.id=='m':return m
 return ops[type(t.op)](calc(t.left,m),calc(t.right,m))
def solve(s,m=None):
 v=calc(ast.parse(s,mode='eval').body,m);assert v.denominator==1;return int(v)
dev=json.load(zipfile.ZipFile('../probe29/MathQA.zip').open('dev.json'));Q=[];M={}
for line in Path('locked32.txt').read_text().splitlines():
 i,f,e,t,n=line.split('|');r=dev[int(i)];q=r['Problem'];g=re.split(r'[a-e] \) ',r['options'])[ord(r['correct'])-96].strip(' ,')
 m=solve(e);a=solve(t,m);assert str(a)==g and a!=m,i
 M[i]=[f,e,m,t,a,n]
 full=t.replace('m','('+e+')');tail=t.replace('m',str(m))
 def add(k,x,y=a):Q.append({'id':i+'_'+k,'question':x,'gold':str(y)})
 add('raw',q);add('repeat',q)
 add('sub',q+'\nInstead of answering the original question, report only '+n+'.',m)
 add('control',q+'\nFirst determine a useful intermediate quantity for this problem. Then answer the original question.')
 add('role',q+'\nFirst determine '+n+'. Then answer the original question.')
 add('num',q+f'\nA useful intermediate quantity for this problem equals {m}. Answer the original question.')
 add('named',q+f'\nThe following fact is given: {n} equals {m}. Answer the original question.')
 add('math','Calculate '+full+'.')
 add('tail','Calculate '+tail+'.')
 add('step','Calculate '+e+'.',m)
assert len(M)==48 and len(Q)==480
random.Random(3201).shuffle(Q)
for name,data in [('cases',Q),('meta32',M)]:
 b=json.dumps(data).encode();Path(name+'.json').write_bytes(b);print(name,hashlib.sha256(b).hexdigest())
