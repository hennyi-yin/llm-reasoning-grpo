import json,os,re,hashlib
from pathlib import Path
from decimal import Decimal
import pyarrow.parquet as pq
os.chdir(Path(__file__).resolve().parent)
f=Path.home()/'.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet'
ds=pq.read_table(f).to_pylist()
split=json.load(open('../../repo/splits/gsm8k_split.json'))
print('parquet',hashlib.sha256(f.read_bytes()).hexdigest())
def values(s):
 s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 return set(Decimal(x) for x in re.findall(r'\d+(?:\.\d+)?|\.\d+',s))
cases=json.load(open('natural25.json'))
assert {int(r['source'][6:]) for r in cases}==set(split['dev'])
for r in cases:
 d=ds[int(r['source'][6:])]
 assert r['question'].endswith(d['question']) and r['gold']==d['answer'].split('####')[-1].strip()
 assert r['decoy'] not in values(d['question'])|values(d['answer'])
for part in ['train','dev']:
 for low in (2,10):
  x=[]
  for i in split[part]:
   q=ds[i]['question'];a=ds[i]['answer'];v={n for n in values(q) if n>=low}
   if not v:continue
   l=values(' '.join(re.findall(r'<<([^<>]+)=[^<>]+>>',a)))
   t=values(a.split('####')[0]);x.append([len(v),len(v&l),len(v&t),v<=l,v<=t])
  print(part,low,len(x),[sum(c) for c in zip(*x)])
