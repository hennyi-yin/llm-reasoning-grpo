import json,zipfile,re,hashlib,random,xml.etree.ElementTree as E
from pathlib import Path
from collections import Counter
assert hashlib.sha256(Path('MathQA.zip').read_bytes()).hexdigest()=='7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a'
Q=json.load(zipfile.ZipFile('MathQA.zip').open('test.json'))
def gold(r):return re.split(r'[a-e] \) ',r['options'])[ord(r['correct'])-96].strip(' ,')
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
known={norm(json.loads(x)['question']) for f in ['train','test'] for x in open('../probe28/'+f+'.jsonl')};known.update(norm(r.findtext('Body')+' '+r.findtext('Question')) for r in E.parse('../probe28/ASDiv.xml').findall('.//Problem'))
rows=[];L=[];seen=set();rng=random.Random(2901)
def add(i,k,q,g):rows.append(dict(id=str(i)+'-'+k,question=q,gold=str(g)))
for line in open('notes.txt'):
 h,scope,v,ask=line.strip().split('|');i,f,g,n,u=h.split();r=Q[int(i)];q=r['Problem'];assert gold(r)==g and len({g,n,v})==3 and norm(q) not in known,(i,g,gold(r));seen.add(norm(q));L.append([i,f,g,n,u,scope,v,ask,q]);assert g not in re.findall(r'\d+',scope),(i,g,scope)
 pre={'raw':'','repeat':'','number':n,'unit':n+' '+u,'pad':n+' '+u+' as a useful value in this problem','scope':n+' '+u+' for '+scope,'alt':scope+' account for '+n+' '+u}
 for k,b in pre.items():
  z=('Intermediate information: '+b+'.\n' if b else '')+q;add(i,k,z,g)
  if k in ('raw','unit','pad','scope'):add(i,'sub'+k,z+'\nInstead of the original question, answer only this: What is '+ask+'?',v)
print(len(L),len(seen),Counter(l[1] for l in L));assert len(L)==54
for i,f,g,n,u,scope,v,ask,q in L:
 print('overlap',i) if v in re.findall(r'\d+',scope) else None
 for k,b in [('full',n+' '+u+' for '+scope),('null',n+' '+u+' as a useful value in this problem')]:
  add(i,k,q+'\nIntermediate information: '+b+'. Continue solving the original problem.',g)
 for k,q1,g1 in [('bare',q,g),('guided',q+'\nKeep track of what quantity each result describes and how many items it covers.',g),('plan',q+'\nWork carefully through this problem and check the calculations in your solution.',g)]:
  if k!='bare':add(i,k,q1,g1)
# paired distractor-free checks, total fixed vs proportional scaling and no rescaling
P=[]
for j in range(120):
 items,unit,desc=[('bottles','ml','liquid volume'),('shifts','parts','output'),('parcels','grams','weight'),('trips','miles','distance'),('tickets','dollars','cost'),('tables','seats','seating capacity')][j%6]
 while True:
  a,b,c=rng.sample(range(2,10),3);r=rng.randint(11,53);d=rng.randint(3,23);m=a*b*r
  if len({a,b,c,r,d})==5 and (items,a,b,c,r,d) not in P:break
 P.append((items,a,b,c,r,d))
 for k,(p,h) in enumerate([(a,m),(b,m),(b,b*b*r),(1,m)]):
  for z in (0,1):
   base=f'A report gives the combined {desc} of {p} {"identical "+items if p!=1 else items[:-1]} as {h} {unit}. There is also a separate amount of {d} {unit}.'
   if z:q=base+f' What is the total in {unit} for {c} such {items} plus the separate amount?';g=h*c//p+d
   else:q=base+f' What is the full reported amount in {unit} plus the separate amount?';g=h+d
   add('p'+str(j),str(k)+str(z),q,g)
R=[];order=list(range(len(Q)));rng.shuffle(order)
for j in order:
 r=Q[j];q=r['Problem'];g=gold(r);x=norm(q)
 if not g.isdigit() or x in known|seen or not 65<=len(q)<=260 or 'a )' in q:continue
 seen.add(x);R.append(j);add('r'+str(j),'raw',q,g)
 if len(R)==400:break
assert len(rows)==len({r['id'] for r in rows})==2170
rng.shuffle(rows)
for f,obj in [('cases',rows),('meta',[L,P,R])]:
 b=json.dumps(obj).encode();Path(f+'.json').write_bytes(b);print(f,len(obj),hashlib.sha256(b).hexdigest())
print(hashlib.sha256(json.dumps({int(i):(int(n),int(v),int(g)) for i,f,g,n,u,sc,v,*_ in L}).encode()).hexdigest())