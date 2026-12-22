from pathlib import Path
import csv,json,hashlib,random
from collections import Counter
from src.extract import numeric_equal,last_boxed
q=json.load(open('questions.json'))
assert list(map(int,q))==random.Random(1213).sample(json.load(open('split.json'))['dev'],64)
assert set(json.load(open('queue.json')))==set(json.load(open('review.json')))
for arm in ['base','sft']:
    rows=json.load(open(arm+'_vllm.json'))
    assert Counter(str(r['id']) for r in rows)==Counter({i:8 for i in q})
    assert all(r['gold']==q[str(r['id'])]['answer'].split('####')[-1].strip() and 0<r['tokens']<=512 for r in rows)
    assert all(r['tokens']==512 for r in rows if r['cut'])
    print(arm,len(rows),sum(r['tokens'] for r in rows),len(set(r['text'] for r in rows)))
    assert '512/512' in Path(arm+'.log').read_text()
cases=json.load(open('cases.json'))
audit=list(csv.DictReader(open('audit.csv')))
bad={r['id']:r['modal_wrong'] for r in csv.DictReader(open('persistent.csv')) if r['always_wrong_arm']=='main' and r['modal_count']=='12'}
assert len(bad)==22 and set(bad)==set(r['id'] for r in audit)
assert all(numeric_equal(last_boxed(cases[i]['sft']),v) for i,v in bad.items())
print('All checks passed')
