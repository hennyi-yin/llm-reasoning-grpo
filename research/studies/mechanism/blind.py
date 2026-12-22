import json,csv,hashlib,random,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
R=Path('../../repo')
rows={}
for m,sub in [('s','sft/checkpoint-436'),('g','grpo/checkpoint-600'),('d','grpo_no_sft/checkpoint-400')]:
 for r in csv.DictReader((R/f'results/dev/{sub}.csv').open()):
  a=rows.setdefault(r['id'],{})
  a[m]=r
assert len(rows)==500
rng=random.Random(760)
keys=[k for k in rows if k!='train-801']
picked=[]
for m in ['g','s']:
 for correct,n in [('False',12),('True',3)]:
  for k in rng.sample([k for k in keys if rows[k][m]['correct']==correct],n):
   keys.remove(k);picked.append((k,m))
rng.shuffle(picked)
json.dump(picked,open('keys.json','w'))
for j,(k,m) in enumerate(picked):
 r=rows[k][m];raw=(R/r['raw_output_path']).read_bytes().replace(b'\r\n',b'\n');assert hashlib.sha256(raw).hexdigest()==r['raw_output_sha256']
 a=json.loads(raw);print(j,a['problem']['question'],a['generation']['text'].split('The final answer')[0][:650],sep='\n')
