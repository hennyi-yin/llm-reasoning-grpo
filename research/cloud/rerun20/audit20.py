import json,hashlib,statistics as st,csv,glob,os
from pathlib import Path
h=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for t in ['sft','grpo']:
 d=json.load(open('results/selected_'+t+'.json'));assert all(h(Path(d['checkpoint'])/k)==v for k,v in d['artifact_sha256'].items());print(t,d['step'])
 for f in sorted(glob.glob('results/dev/'+t+'/*.csv')):
  r=list(csv.DictReader(open(f)));assert len(r)==500;print(Path(f).stem,sum(i['correct'].lower() in ('true','1') for i in r),round(st.mean(int(i['n_tokens']) for i in r)))
for f in glob.glob('checkpoints/*/checkpoint-*'):
 assert json.load(open(f+'/trainer_state.json'))['global_step']==int(f.split('-')[-1]);assert os.path.getsize(f+'/adapter_model.safetensors')>1000000
D={}
for t in ['direct','old','goal']:
 r=json.load(open('followup/'+t+'.json'));assert len(r)==len(set(i['id'] for i in r))==1319;assert all(h(i['raw_output_path'])==i['raw_output_sha256'] for i in r);D[t]=r
 print(t,sum(i['correct'] for i in r),sum(i['has_boxed'] for i in r),sum(i['truncated'] for i in r),round(st.mean(i['n_tokens'] for i in r),1))
assert len({i['protocol_sha256'] for r in D.values() for i in r})==1
assert all(len({(i['id'],i['question_sha256']) for i in row})==1 for row in zip(*D.values()))
print('aligned')