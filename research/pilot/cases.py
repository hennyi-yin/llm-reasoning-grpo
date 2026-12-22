import csv,json,hashlib
from pathlib import Path
repo=Path('../repo')
cases={r['id']:{} for r in csv.DictReader(open('persistent.csv')) if r['modal_count']=='12'}
for stage in ['sft/checkpoint-436','grpo/checkpoint-600','grpo_no_sft/checkpoint-600']:
    for r in csv.DictReader(open(repo/f'results/dev/{stage}.csv')):
        i=r['id'].split('-')[1]
        if i not in cases:continue
        raw=(repo/r['raw_output_path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['raw_output_sha256']
        d=json.loads(raw)
        cases[i]['question']=d['problem']['question']
        cases[i][stage.split('/')[0]]=d['generation']['text']
Path('cases.json').write_text(json.dumps(cases,indent=2))
