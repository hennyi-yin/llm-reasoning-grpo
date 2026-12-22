import ast,collections,hashlib,json,operator,random,re,zipfile
from fractions import Fraction
from pathlib import Path
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(t,m=None):
 if isinstance(t,ast.Constant) and type(t.value)==int:return Fraction(t.value)
 if isinstance(t,ast.Name) and t.id=='m' and m is not None:return m
 assert isinstance(t,ast.BinOp)
 return ops[type(t.op)](calc(t.left,m),calc(t.right,m))
def solve(s,m=None):
 v=calc(ast.parse(s,mode='eval').body,m)
 assert v.denominator==1 and v>0
 return int(v)
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
assert hashlib.sha256(Path('MathQA.zip').read_bytes()).hexdigest()=='7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a'
z=zipfile.ZipFile('MathQA.zip')
dev=json.load(z.open('dev.json'))
seen={norm(x['Problem']) for x in json.load(z.open('test.json'))}
seen.update(norm(json.loads(x)['question']) for f in ['train','test'] for x in open(f+'.jsonl'))
Q=[];M={}
for line in Path('locked32.txt').read_text().splitlines():
 i,f,e,t,n=line.split('|');r=dev[int(i)];q=r['Problem'];g=re.split(r'[a-e] \) ',r['options'])[ord(r['correct'])-96].strip(' ,')
 m=solve(e);a=solve(t,m);assert str(a)==g and a!=m and t.count('m')==1 and norm(q) not in seen and not re.search(r'\d',n),i
 assert m not in map(int,re.findall(r'\d+',q)),i
 seen.add(norm(q));M[i]=[f,e,m,t,a,n]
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
assert len(M)==48 and len(Q)==len(set(x['id'] for x in Q))==480
random.Random(3201).shuffle(Q)
for name,data in [('cases32',Q),('meta32',M)]:
 b=json.dumps(data).encode();Path(name+'.json').write_bytes(b);print(name,hashlib.sha256(b).hexdigest())
print(collections.Counter(v[0] for v in M.values()))
