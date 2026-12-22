from scan import R
import json,random,re,hashlib
from pathlib import Path
edits={1:[('Grade 5','the same grade')],56:[('his three cousins Sandra, Amy and Ruth in the ratio 2:1:3 respectively','his cousins, giving Sandra and Amy amounts in the ratio 2:1 respectively')],74:[('on August 17th','on the same calendar day'),('on August 17','on their shared birthday')],139:[('who has been working for 6 years and ','')],154:[('4-part ','')],188:[('There are 9 rooms in the house. ','')],217:[(' that are graded out of 100','')],255:[(' and 75% will be another type of fish','')],283:[('4 days later','later')],338:[(' at 8:00','')],339:[('a 4 x 100 relay race','a relay race')],363:[(', a burger weighs 5 ounces, and a pie weighs 10 ounces','')],449:[('4 buses were hired','Buses were hired')],472:[(', 13 black, 36 green, 28 purple, 32 yellow','')],476:[(', and the other 10% choose to go to other schools','')],492:[('4 canvases','The canvases')]}
rows=[];U={r['id']:r for r in json.load(open('cases.json'))};rand=random.Random(2602)
for j,r in enumerate(R):
 key=r['id'];q=r['question'];a=U[key+'-none'];x=a['decoy'];assert q==a['question']
 def new(k,t):rows.append(dict(a,id=key+'-'+k,kind=k,question=t))
 if j in edits:
  z=q
  for u,v in edits[j]:assert u in z,(j,u);z=z.replace(u,v)
  new('cut',z)
 y=rand.choice([n for n in range(11,99) if str(n) not in q+r['answer'] and n!=x])
 for k in ('none','count'):
  t=U[key+'-'+k]['question']
  for h,s in [('care','Read the information carefully before solving the problem.'),('focus','Ignore information that is irrelevant to the question.')]:new(h+k,s+'\n'+t)
 for k in ('count','latecount'):
  t=U[key+'-'+k]['question'];assert t.count(str(x))==1
  new('redo'+k,t);new('swap'+k,t.replace(str(x),str(y)));rows[-1]['decoy']=y
rand.shuffle(rows);assert len(rows)==len({r['id'] for r in rows})==4016
b=json.dumps(rows).encode();Path('follow.json').write_bytes(b);print(len(rows),hashlib.sha256(b).hexdigest())
