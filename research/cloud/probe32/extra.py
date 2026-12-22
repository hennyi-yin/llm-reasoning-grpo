import json,random,hashlib
from pathlib import Path
M=json.load(open('meta32.json'));Q=[]
for l in Path('parts.txt').read_text().splitlines():
 i,x,y=l.split('|');f,e,m,t,a,n=M[i];assert y.count('@')==1 and x.endswith('?') and y.endswith('?')
 def add(k,s,g):Q.append(dict(id=i+'_'+k,question=s,gold=str(g)))
 add('one',x,m);add('two',y.replace('@',str(m)),a)
 add('join','Solve the first problem. Use its answer in place of [X] in the second problem. Report only the answer to the second problem.\nFirst: '+x+'\nSecond: '+y.replace('@','[X]'),a)
 add('given','Use the given answer in place of [X] in the second problem. Report only the answer to the second problem.\nFirst: '+x+' Answer: '+str(m)+'.\nSecond: '+y.replace('@','[X]'),a)
assert len(Q)==len(set(x['id'] for x in Q))==192
random.Random(3202).shuffle(Q);b=json.dumps(Q).encode();print(hashlib.sha256(b).hexdigest());Path('extra.json').write_bytes(b)
