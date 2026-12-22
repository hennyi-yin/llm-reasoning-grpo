import json,zipfile,re,random,operator,xml.etree.ElementTree as E
from fractions import Fraction as F
from pathlib import Path
def norm(q):return ' '.join(re.findall('[a-z]+',q.lower()))
def load(f):return json.load(zipfile.ZipFile('MathQA.zip').open(f+'.json'))
known={norm(r['Problem']) for r in load('test')}
known.update(norm(json.loads(x)['question']) for f in ['train','test'] for x in open(f+'.jsonl'))
known.update(norm(r.findtext('Body')+' '+r.findtext('Question')) for r in E.parse('ASDiv.xml').findall('.//Problem'))
for split in ['dev','train']:
 out=[]
 for j,r in enumerate(load(split)):
  q=r['Problem'];g=re.split(r'[a-e] \) ',r['options'])[ord(r['correct'])-96].strip(' ,')
  if not g.isdigit() or not 58<=len(q)<=250 or norm(q) in known or 'a )' in q:continue
  f=r['annotated_formula'];steps=[]
  def val():
   if not tokens:raise ValueError()
   op=tokens.pop(0)
   if op.isdigit():return int(op),op
   a,s=val();b,t=val()
   v={'add':operator.add,'subtract':operator.sub,'multiply':operator.mul,'divide':operator.truediv}[op](F(a),F(b))
   if v.denominator!=1 or min(a,b,v)<2 or v>100000:raise ValueError()
   e='('+s+' '+dict(add='+',subtract='-',multiply='*',divide='/')[op]+' '+t+')'
   steps.append((e,int(v)));return int(v),e
  if not re.fullmatch('[a-z0-9(), ]+',f):continue
  tokens=re.findall('[a-z]+|[0-9]+',f)
  try:v,e=val()
  except (KeyError,ValueError,ZeroDivisionError):continue
  nums=set(map(int,re.findall(r'\d+',q)))
  if tokens or str(v)!=g or v in nums or not 2<=len(steps)<=5 or steps[0][1] in nums|{v} or not set(map(int,re.findall(r'\d+',e)))<=nums|{100,60,24,12,7,10,2}:continue
  known.add(norm(q));out.append([split,j,q,steps])
 print(split,len(out))
 with open('pool32'+split+'.txt','w') as h:
  for s,j,q,st in out:print(j,q,st[-1][0],'=',st[-1][1],file=h)
