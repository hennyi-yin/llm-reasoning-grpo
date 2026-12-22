from pathlib import Path
import json,pyarrow as pa,pyarrow.parquet as pq
def key(q):return ''.join(c.lower() for c in q if c.isalnum())
old=set()
for path in (Path.home()/'.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main').glob('*.parquet'):
    old.update(key(x) for x in pq.read_table(path)['question'].to_pylist())
print('gsm8k distinct',len(old))
data=pa.ipc.open_stream('gsm1k.arrow').read_all().to_pylist()
rows=[dict(ID=str(i),Body='',Question=r['question'],Answer=r['answer']) for i,r in enumerate(data)]
json.dump(rows,open('gsm1k.json','w'))
for name in ['svamp','gsm1k']:
    d=json.load(open(name+'.json'))
    keys=[key(r['Body']+' '+r['Question']) for r in d]
    print(name,len(keys),len(set(keys)),len(set(keys)&old))
fresh=[r for r in rows if key(r['Question']) not in old]
print('exclude',[r['ID'] for r in rows if r not in fresh])
assert len(fresh)==1201
json.dump(fresh,open('fresh.json','w'))
