import pyarrow.parquet as pq
import json,re,hashlib
from pathlib import Path
f=Path.home()/'.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet'
data=pq.read_table(f).to_pylist()
ids=json.load(open('../repo/splits/gsm8k_split.json'))['train']
assert len(set(ids))==6973
def counts(z):
    return dict(n=len(z),multi=sum(len(re.findall(r'=\s*\$?\s*(-?\d+(?:\.\d+)?)(?![\d/]|\.\d)',t.replace(',','')))>=2 for t in z),ask=sum(t.lower().startswith('the question asks') for t in z),eq_first_line=sum('=' in t.splitlines()[0] for t in z))
z=[re.sub(r'<<[^>]*>>','',data[i]['answer'].rsplit('####',1)[0]).strip() for i in ids]
out={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'train':counts(z)}
for name in ['base_greedy','sft_greedy','direct','main','removed','added']:
    y=json.load(open('gcp-results/svamp_'+name+'.json'))
    out[name]=counts([r.get('short') or r['text'] for r in y])
print(out)
Path('phase2/style.json').write_text(json.dumps(out,indent=2))
