from verify29 import *
import csv,zlib,base64,random,xml.etree.ElementTree as E
assert hashlib.sha256(json.dumps(triples).encode()).hexdigest()=='a6e093415e3c538635c78e079beff2bb5ed2734c5e197a46a0b16e6968ce8ff4'
assert hashlib.sha256(Path('MathQA.zip').read_bytes()).hexdigest()=='7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a'
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
seen={norm(json.loads(x)['question']) for f in ['train','test'] for x in open(f+'.jsonl')}
seen.update(norm(r.findtext('Body')+' '+r.findtext('Question')) for r in E.parse('ASDiv.xml').findall('.//Problem'))
assert not any(norm(q[i]['Problem']) in seen for i in triples)
seen.update(norm(q[i]['Problem']) for i in triples)
rng=random.Random(2901);P=[];R=[]
for j in range(120):
 it='bottles shifts parcels trips tickets tables'.split()[j%6]
 while True:
  a,b,c=rng.sample(range(2,10),3);r=rng.randint(11,53);d=rng.randint(3,23)
  if len({a,b,c,r,d})==5 and (it,a,b,c,r,d) not in P:break
 P.append((it,a,b,c,r,d))
order=list(range(len(q)));rng.shuffle(order)
for j in order:
 r=q[j];s=r['Problem'];x=norm(s);g=re.split(r'[a-e] \) ',r['options'])[ord(r['correct'])-96].strip(' ,')
 if not g.isdigit() or x in seen or not 65<=len(s)<=260 or 'a )' in s:continue
 seen.add(x);R.append((j,g))
 if len(R)==400:break
keys='raw repeat number unit pad scope alt subraw subunit subpad subscope full null guided plan'.split()
L={'main':[(i,k,v if k.startswith('sub') else g,n,'','','') for i,(n,v,g) in triples.items() for k in keys],'ref':[(j,'raw',g,'','','','') for j,g in R],'probe':[]}
for j,(it,a,b,c,r,h) in enumerate(P):
 for k,(p,m) in enumerate([(a,a*b*r),(b,a*b*r),(b,b*b*r),(1,a*b*r)]):
  for z in (0,1):L['probe'].append((j,str(k)+str(z),(m*c//p if z else m)+h,m,p,c if z else '',h))
total=0
with open('scores29.csv','w',newline='') as file:
 w=csv.writer(file);w.writerow('set id condition gold anchor count target extra direct staged base sft'.split())
 for line in open('scores29.b64'):
  k,h,b=line.split(maxsplit=2);s=zlib.decompress(base64.b64decode(b));assert hashlib.sha256(s).hexdigest()==h
  bits=''.join(format(x,'08b') for x in s);n=len(L[k]);mask=bits[:n];total+=3*n+mask.count('1')
  for j,row in enumerate(L[k]):w.writerow([k,*row,*[bits[n*t+j] if t!=3 or mask[j]=='1' else '' for t in range(1,5)]])
  print(k,n,mask.count('1'),[bits[n*t:n*t+n].count('1') for t in range(1,5)])
assert total==7710
