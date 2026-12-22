import csv,hashlib,json,zlib,base64,re,random
from pathlib import Path
from collections import Counter
raw=zlib.decompress(base64.b64decode(Path('scores28.b64').read_bytes()))
assert len(raw)==1800 and hashlib.sha256(raw).hexdigest()=='6e5509b620e0ac0959c183db4f736e728f9245e1bc1d497a59bb80015265f158'
data=Path('clean28.json').read_bytes()
assert hashlib.sha256(data).hexdigest()=='62101bb565c56ca848a01f0d29808a2839316bbb0c2ed2bc81f502c497be1760'
L=json.loads(data)
tags="""FC LU FN LU LM FB FB FN LU FD
FD XX LU FA LU FU XX FU LB FA
FB LB FB FA LB XX LM LD LU FD
FN LM FC FD LB XX XX FA FB FB
LB XX XX FB FA FM FA LB LB FN
FD FB XX FB FD LB LU LA FA FB
FB FB FA FB FB FB LM LU LB LB
XX LB FB FN LM LB FC LM FC FM
LU LB LD LB FB FU LM LB FM LM"""
assert hashlib.sha256(tags.encode()).hexdigest()=='a4ffb85aa76bbd0ec7efa635b618461d2e3b251b3c28e9e392ba535ed59df644'
models=['direct','old','base','archive_sft']
T={a:[list(map(int,format(x,'06b'))) for x in raw[k*450:(k+1)*450]] for k,a in enumerate(models)}
B=[(a,j) for a in models[:2] for j,t in enumerate(T[a]) if not t[0]]
random.Random(2801).shuffle(B)
labels=dict(zip(B,tags.split(),strict=True))
with open('scores28.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('id source operations model raw repeat control pair expr unit blind_id first_error'.split())
 for a,t in T.items():
  for j,(i,q,g,e,r,src) in enumerate(L):
   w.writerow([i,src,len(re.findall('[-+*/]',r)),a,*t[j],B.index((a,j)) if (a,j) in labels else '',labels.get((a,j),'')])
  print(a,list(map(sum,zip(*t))),Counter(v for (m,j),v in labels.items() if m==a))
