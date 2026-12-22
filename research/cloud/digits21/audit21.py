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
import re
for t in ['sft','grpo']:
 rows=[]
 for f in glob.glob('results/dev/'+t+'/checkpoint-*.csv'):
  r=list(csv.DictReader(open(f))); assert len(set(i['id'] for i in r))==500 and all(h(i['raw_output_path'])==i['raw_output_sha256'] for i in r)
  rows.append((sum(i['correct'].lower() in ('true','1') for i in r),-int(Path(f).stem.split('-')[-1])))
 assert len(rows)==(2 if t=='sft' else 12)
 d=json.load(open('results/selected_'+t+'.json')); assert max(rows)==(d['correct'],-d['step'])
for k,r in D.items():
 text=[json.load(open(i['raw_output_path']))['generation']['text'] for i in r];print(k,'median',st.median(i['n_tokens'] for i in r),'digits only',sum(s.isdigit() for s in text),'repeat100',sum(bool(re.search(r'([0-9])\1{99}',s)) for s in text))
 old=json.load(open('../../../../rerun20/evidence/goal/experiment/followup/'+k+'.json'));assert all((i['id'],i['question_sha256'],i['protocol_sha256'])==(j['id'],j['question_sha256'],j['protocol_sha256']) for i,j in zip(old,r));print('same model',old[0]['model_sha256']==r[0]['model_sha256'],'flips',sum(i['correct']!=j['correct'] for i,j in zip(old,r)))
print('AUDIT PASSED')

prev=json.load(open('../../../original21/followup/goal/manifest.json'));curr=json.load(open('followup/goal/manifest.json'));assert prev['identity']==curr['identity'] and prev['items']==curr['items'];print('replicate raw hash matches',sum(curr['raw_sha256'][k]==v for k,v in prev['raw_sha256'].items()),'of',len(prev['raw_sha256']))
for arm,r in D.items():
 ledger=json.load(open('followup/'+arm+'/manifest.json'));assert ledger['status']=='complete' and not ledger['in_flight'] and len(ledger['raw_sha256'])==1319 and ledger['items']==curr['items'];assert all(ledger['raw_sha256'][x['id']]==x['raw_output_sha256'] for x in r)
print('all ledgers verified')
