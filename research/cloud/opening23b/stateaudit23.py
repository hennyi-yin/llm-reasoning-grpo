from pathlib import Path as P
import json,hashlib
root=P('evidence/goal/experiment'); filehash=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
entries=lambda p:{f:h for h,f in (s.split(maxsplit=1) for s in p.read_text().splitlines())}
s=entries(P('audit23/state23.sha256')); out=entries(P('audit23/outputs23.sha256')); rec=entries(P('interrupted/recovery.sha256'))
assert filehash(P('interrupted23.sha256'))==filehash(P('audit23/interrupted23.sha256'))
for f,h in rec.items(): assert s['checkpoints/sft/checkpoint-436/'+f]==h
required={'optimizer.pt','scheduler.pt','rng_state.pth','adapter_model.safetensors','adapter_config.json','trainer_state.json','training_args.bin'}
for phase,steps in [('sft',[436,872]),('grpo',list(range(50,601,50)))]:
    for step in steps:
        prefix=f'checkpoints/{phase}/checkpoint-{step}/'
        files={k[len(prefix):] for k in s if k.startswith(prefix)}
        assert files>=required
        assert (root/prefix/'backup.ok').exists()
        for f in ['adapter_model.safetensors','adapter_config.json','trainer_state.json']:
            assert filehash(root/prefix/f)==s[prefix+f]
        assert json.loads((root/prefix/'trainer_state.json').read_text())['global_step']==step
        print(phase,step,len(files),'OK')
assert len([k for k in s if k.endswith('/optimizer.pt')])==14
print('states',len(s),'outputs',len(out),'recovered',len(rec));print('states sha',filehash(P('audit23/state23.sha256')))
for k,h in out.items(): assert filehash(root/k)==h,k
print('ALL_VERIFIED')
