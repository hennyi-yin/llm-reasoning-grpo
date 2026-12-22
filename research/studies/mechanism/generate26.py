"""Regenerate the exact two GPU input files from local pinned GSM8K development records."""
from pathlib import Path
import random,json,re,hashlib
p=Path(__file__).resolve().parent
a=json.loads((p/'natural25.json').read_bytes())
assert hashlib.sha256((p/'natural25.json').read_bytes()).hexdigest()=='b7bbb4ff757ecad64c4fd4a227b3f3d6c787ac96b11ed58e4e5cfaa0dbfd6255'
U={r['id']:r for r in a}
add=[]
for key in sorted({r['source'] for r in a}):
 q=U[key+'-none']['question']
 ends=list(re.finditer(r'(?<=[.!?])\s+(?=[A-Z])',q))
 idx=ends[-1].end() if ends else 0
 for k in ['none','words','count','code']:
  r=U[key+'-'+k];new='repeat' if k=='none' else 'late'+k
  extra=r['question'][:-len(q)]
  add.append(dict(r,id=key+'-'+new,kind=new,question=q[:idx]+extra+q[idx:]))
def save(rows,name,seed,digest):
 (random.Random(seed) if name=="cases" else rand).shuffle(rows)
 b=json.dumps(rows,ensure_ascii=name=='follow').encode()
 assert hashlib.sha256(b).hexdigest()==digest,hashlib.sha256(b).hexdigest()
 (p/(name+'26.json')).write_bytes(b)
 print(name,len(rows),digest)
save(a+add,'cases',2601,'9103949b140cab0ca862e999af45c1b139917b9daa0f2c75c0039b06db71d87a')
data=json.load(open(p/'data.json'));ids=sorted({r['source'] for r in a},key=lambda x:int(x.split('-')[1]))
edits={1:[('Grade 5','the same grade')],56:[('his three cousins Sandra, Amy and Ruth in the ratio 2:1:3 respectively','his cousins, giving Sandra and Amy amounts in the ratio 2:1 respectively')],74:[('on August 17th','on the same calendar day'),('on August 17','on their shared birthday')],139:[('who has been working for 6 years and ','')],154:[('4-part ','')],188:[('There are 9 rooms in the house. ','')],217:[(' that are graded out of 100','')],255:[(' and 75% will be another type of fish','')],283:[('4 days later','later')],338:[(' at 8:00','')],339:[('a 4 x 100 relay race','a relay race')],363:[(', a burger weighs 5 ounces, and a pie weighs 10 ounces','')],449:[('4 buses were hired','Buses were hired')],472:[(', 13 black, 36 green, 28 purple, 32 yellow','')],476:[(', and the other 10% choose to go to other schools','')],492:[('4 canvases','The canvases')]}
rows=[];U={r['id']:r for r in a+add};rand=random.Random(2602)
for j,key in enumerate(ids):
 q=data[key]['q'];item=U[key+'-none'];x=item['decoy'];assert q==item['question']
 def new(k,t):rows.append(dict(item,id=key+'-'+k,kind=k,question=t))
 if j in edits:
  z=q
  for u,v in edits[j]:assert u in z,(j,u);z=z.replace(u,v)
  new('cut',z)
 y=rand.choice([n for n in range(11,99) if str(n) not in q+data[key]['a'] and n!=x])
 for k in ('none','count'):
  t=U[key+'-'+k]['question']
  for h,s in [('care','Read the information carefully before solving the problem.'),('focus','Ignore information that is irrelevant to the question.')]:new(h+k,s+'\n'+t)
 for k in ('count','latecount'):
  t=U[key+'-'+k]['question'];assert t.count(str(x))==1
  new('redo'+k,t);new('swap'+k,t.replace(str(x),str(y)));rows[-1]['decoy']=y
save(rows,'follow',2602,'e5ef73e3c60b0eb5de7be55277b7efd7c376c11d72dee626fd4266e261b708af')

