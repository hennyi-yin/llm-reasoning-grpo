import json,hashlib
from pathlib import Path
from src.followup_answers import final_candidate
q={}
for p in Path('.').glob('*_vllm.json'):
    for r in json.loads(p.read_text()):
        t=r['text']
        if final_candidate(t,numeric=True)[1]=='review' and not r['cut']:
            q[hashlib.sha256(t.encode()).hexdigest()]=t
Path('queue.json').write_text(json.dumps(dict(sorted(q.items())),indent=2))
for k,t in sorted(q.items()):print(k[:6],t[-64:].replace('\n',' '))
