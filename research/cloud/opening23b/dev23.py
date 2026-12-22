import json,hashlib,csv,statistics as st
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
H=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
ids=None
for phase,steps in [('sft',[436,872]),('grpo',range(50,601,50))]:
    selected=read('results/selected_'+phase+'.json')
    scores={}
    for step in steps:
        name='checkpoint-'+str(step);folder=Path('checkpoints')/phase/name
        assert read(folder/'trainer_state.json')['global_step']==step
        assert (folder/'adapter_model.safetensors').stat().st_size>1000000
        with open('results/dev/'+phase+'/'+name+'.csv') as f:rows=list(csv.DictReader(f))
        keys=[(r['id'],r['question_sha256']) for r in rows]
        if ids is None:ids=keys
        assert len(set(keys))==len(rows)==500 and keys==ids
        assert all(H(r['raw_output_path'])==r['raw_output_sha256'] for r in rows)
        scores[step]=sum(r['correct'].lower() in ('true','1') for r in rows)
        eq=sum('=' in read(r['raw_output_path'])['generation']['text'].strip().split('\n')[0] for r in rows)
        print(phase,step,scores[step],'first eq',eq,'length',round(st.mean(int(r['n_tokens']) for r in rows),2))
    assert selected['step']==max(scores,key=scores.get)
    assert all(H(Path(selected['checkpoint'])/k)==v for k,v in selected['artifact_sha256'].items())
    print('selection',phase,selected['step'])
