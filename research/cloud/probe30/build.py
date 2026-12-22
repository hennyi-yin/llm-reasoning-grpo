import json,re,random,xml.etree.ElementTree as E,collections
from pathlib import Path
p=Path('../probe28');seen={l[0] for l in json.load(open(p/'clean28.json'))}
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
train={norm(json.loads(s)['question']) for f in ['train','test'] for s in open(p/(f+'.jsonl'))}
switch=dict(l.split(' ',1) for l in '''0034 How many more cents did the yoyo cost than the whistle?
0051 How many more balloons did she blow up in the morning than in the afternoon?
0053 How many more bottles than cans did they pick up?
0058 How many more packs of noodles than packs of cookies did she buy?
0059 How many more gold fish than blue fish did he buy?
0061 How many more girls than boys are there?
0062 How many more candies does Linda have than Chloe?
0065 How many more shells did Lino pick up in the afternoon than in the morning?
0046 How many cents did she spend in all?
1257 How many cookies do they have together?
1258 How many cats do they have in total?
1259 How many red roses do they have together?
1260 How many books do they have altogether?
1265 How many points did the friends score in total?
1268 How many dollars did Paul have before spending the money?
1274 How many times did Kale mow his lawn over both seasons?
0545 How many centimeters longer is the sandbox than it is wide?
0566 How many feet longer is the room than it is wide?
1525 By how many inches does the length exceed the width?
1611 How many inches wider than long was the paper?
1613 How many inches wider than long was the book?
1621 How many inches taller than wide was the poster?
1629 By how many feet does the length exceed the width?
1635 How many miles longer than wide was the island?
0153 How many cents would remain after buying a pencil?
0482 how many stones would be left after making the first bracelet?
0494 how many pretzels would be left after taking out a serving?
0505 how many pieces would be left after making the first star?
0513 How many pages remained after the first day?
0514 how many pages remained after the first day?
0546 How many more apples did Sarah pick than her brother?
0578 how many cents would remain after buying a gumdrop?'''.splitlines())
ops='+-*/';names=['addition','subtraction','multiplication','division'];Q=[];M={}
def add(i,k,b,q,x,y,o):
 x,y=max(x,y),min(x,y);v=[x+y,x-y,x*y,x/y];g=v[ops.index(o)];assert g==int(g)
 t=i+'_'+k;Q.append(dict(id=t,question=b+' '+q,gold=str(int(g))));M[t]=[x,y,o,k,i];return g
for r in E.parse(p/'ASDiv.xml').findall('.//Problem'):
 i=r.get('ID');b=r.findtext('Body');q=r.findtext('Question');f=(r.findtext('Formula') or '').strip();m=re.fullmatch(r'(\d+)([-+*/])(\d+)=(\d+)',f)
 if i in seen or len(b)>150 or re.search(r'\d',q) or not m or norm(b+' '+q) in train:continue
 i=i[6:];x,o,y,g=m.groups();x,y=int(x),int(y)
 if sorted(map(int,re.findall(r'\d+',b)))!=sorted([x,y]) or min(x,y)<2 or x==y or len({x,y,x+y,abs(x-y),x*y,max(x,y)/min(x,y)})<6:continue
 assert add(i,'raw',b,q,x,y,o)==int(g),i
 for k,w in [('neutral','arithmetic'),('hint',names[ops.index(o)])]:add(i,k,b,q+' Use '+w+' to solve this problem.',x,y,o)
 if i in switch:
  h='+' if o=='-' else '-';add(i,'flip',b,switch[i],x,y,h);add(i,'calc',f'Calculate {max(x,y)} {h} {min(x,y)}.','',x,y,h)
print(set(switch)-{v[-1] for v in M.values()})
rng=random.Random(3001)
for j,(y,z) in enumerate(rng.sample([(y,z) for y in range(3,22) for z in range(3,17) if y!=z],72)):
 x=y*z;i='G'+str(j);b='A rectangular '+['field','pool','playground','garden'][j%4]+f' is {x} meters long and {y} meters wide.'
 for o,q in zip(ops,['How many meters would it take to walk along a long edge followed by a short edge?','How many meters longer is it than it is wide?','What is its area in square meters?','How many times as long as its width is its length?']):
  add(i,'story'+o,b,q,x,y,o);add(i,'arith'+o,f'Calculate {x} {o} {y}.','',x,y,o)
print(len(Q),collections.Counter(v[2] for v in M.values() if v[3]=='raw'));rng.shuffle(Q);json.dump(Q,open('cases.json','w'));json.dump(M,open('meta.json','w'))
