import xml.etree.ElementTree as E,re,json,hashlib,ast,operator,random
from fractions import Fraction
from pathlib import Path
from collections import Counter
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
known={norm(json.loads(x)['question']) for f in ['train','test'] for x in open(f+'.jsonl')}
def calc(t):
 if isinstance(t,ast.Constant):return Fraction(str(t.value))
 return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(t.op)](calc(t.left),calc(t.right))
def first(t):
 for c in (t.left,t.right):
  if isinstance(c,ast.BinOp):return first(c)
 return ast.unparse(t)
L=[];seen=set()
for r in E.parse('ASDiv.xml').findall('.//Problem'):
 q=(r.findtext('Body')+' '+r.findtext('Question')).strip();f=r.findtext('Formula') or '';a=r.findtext('Answer') or ''
 m=re.fullmatch(r'([0-9.+*/() -]+)=\s*(\d+)\s*',f.strip())
 if not m or len(re.findall('[-+*/]',m[1]))<2 or not re.match(m[2]+r'(?![\d.])',a.strip()) or norm(q) in seen|known:continue
 try:
  t=ast.parse(m[1].strip(),mode='eval').body
  if calc(t)!=int(m[2]):continue
  e=first(t)
 except Exception:continue
 seen.add(norm(q));L.append([r.get('ID'),q,m[2],e,m[1],r.get('Source')])
Path('clean28.json').write_text(json.dumps(L));assert hashlib.sha256(Path('clean28.json').read_bytes()).hexdigest()=='62101bb565c56ca848a01f0d29808a2839316bbb0c2ed2bc81f502c497be1760'
rows=[]
for i,q,g,e,f,src in L:
 x,o,y=e.split();assert o in '+-*/'
 for k,s in dict(raw='',repeat='',control='First step: find an intermediate quantity.',pair=f'First step: use {x} and {y}.',expr=f'First step: compute {e}.',unit='Before calculating, name what each number measures.').items():rows.append(dict(id=i+'-'+k,question=(s+'\n' if s else '')+q,gold=g))
random.Random(2801).shuffle(rows);Path('cases.json').write_text(json.dumps(rows));print(len(rows),Counter(r[-1] for r in L).most_common(5))