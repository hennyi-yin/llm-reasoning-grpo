import json,csv,hashlib,os, re
from pathlib import Path
import pyarrow.parquet as pq
os.chdir(Path(__file__).resolve().parent)
R=Path('../../..')
H=lambda b:hashlib.sha256(b).hexdigest()
ref={}
for split in ['test','train']:
 f=Path.home()/f'.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/{split}-00000-of-00001.parquet'
 for i,x in enumerate(pq.read_table(f).to_pylist()):ref[f'{split}-{i}']=x
D={}
def add(r,m):
 k=r['id'];raw=(R/r['raw_output_path']).read_bytes().replace(b'\r\n',b'\n');assert H(raw)==r['raw_output_sha256']
 j=json.loads(raw);x=ref[k];assert j['problem']['question']==x['question'] and H(x['question'].encode())==r['question_sha256']
 assert j['problem']['id']==k and j['identity']['protocol_sha256']==r['protocol_sha256']
 v=D.setdefault(k,dict(q=x['question'],a=x['answer']));assert m not in v
 v[m]=[int(r['correct']=='True'),j['generation']['text']]
for m,sub in [('s','sft/checkpoint-436'),('g','grpo/checkpoint-600'),('d','grpo_no_sft/checkpoint-400')]:
 for r in csv.DictReader((R/f'results/dev/{sub}.csv').open()):add(r,m)
for r in csv.DictReader((R/'results/per_problem.csv').open()):
 m={'base':'b','sft':'s','ablation':'d','grpo':'g'}.get(r['model'])
 if m and r['task']=='gsm8k':add(r,m)
assert len(D)==1819 and sum(len(v)-2 for v in D.values())==6776
json.dump(D,open('data.json','w'))
for i,(k,m) in enumerate(json.load(open('keys.json'))):
 print(i,k,m,D[k][m][0],D[k]['d'][0],D[k]['a'].split('####')[-1])
