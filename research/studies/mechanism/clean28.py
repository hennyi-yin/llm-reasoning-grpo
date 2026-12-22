import xml.etree.ElementTree as E,re,json,hashlib,ast,operator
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
print(len(known),len(L),Counter(x[3].split()[1] for x in L))
Path('clean28.json').write_text(json.dumps(L))
