import sys,json,gzip,hashlib
from pathlib import Path
from judge.src.extract import to_decimal,last_boxed
from judge.src.rewards import correctness_reward,format_reward
refs=json.load(open('dev22.json'));assert len(refs)==len(set(r['id'] for r in refs))==500
p=Path('data22');n=m=0;fps=set();used=set()
for f in sorted(p.glob('*.json.gz')):
 d=json.load(gzip.open(f));a,base=f.name.split('.')[0].split('-');i=int(base)
 assert a==d['arm'] and len(d['rows'])==50 and i%50==0
 fps.add(d['prompts'])
 for r,g in zip(d['rows'],refs[i:i+50],strict=True):
  assert (a,g['id']) not in used;used.add((a,g['id']))
  assert all(r[k]==g[k] for k in ('id','question','gold'))
  z=r['samples'];assert len(z)==32
  txt=[s[5] for s in z];c=correctness_reward(txt,[g['gold']]*32);fmt=format_reward(txt)
  for s,t,h in zip(z,c,fmt,strict=True):
   val=to_decimal(last_boxed(s[5]));assert int(t)==s[0] and (h>0)==s[1] and (None if val is None else str(val.normalize()))==s[4]
   n+=1
for f in sorted(p.glob('cue*.meta')):
 for r,g in zip(json.load(open(f)),refs,strict=True):
  assert r['id']==g['id'] and correctness_reward([r['text']],[g['gold']])[0]==r['correct'] and (format_reward([r['text']])[0]>0)==r['fmt'];m+=1
print('rejudged',n,m,'prompts',fps)
if '--final' in sys.argv:assert len(fps)==1 and n==64000 and m==4000 and len(used)==2000
