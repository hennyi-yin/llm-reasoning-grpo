"""Standalone follow-up ledger. Keep all published ledgers intact."""
import hashlib,json,sys,tarfile,urllib.request
from pathlib import Path
from src.common import load_config,write_json
from src.evaluate import EvaluationStore,_identity,_make_generator,_text_digest,_digest,validate_config
from src.training import memory_decision
from src.merge import merge
from src.select_checkpoint import artifact_fingerprint

def controls():
    m=memory_decision()
    for name,out in [('sft','archive_sft'),('grpo','old'),('ablation','direct')]:
        meta=load_config('references/selected_'+name+'.json')
        adapter=Path('references')/name
        adapter.mkdir(exist_ok=True)
        archive=adapter/'archive.tar.gz'
        if not archive.exists():
            urllib.request.urlretrieve('https://github.com/hennyi-yin/llm-reasoning-grpo/releases/download/v1.0.0/'+name+'-adapter.tar.gz',archive)
        with tarfile.open(archive) as f:
            for key in ['adapter_config.json','adapter_model.safetensors']:
                data=f.extractfile(key).read()
                if hashlib.sha256(data).hexdigest()!=meta['artifact_sha256'][key]:raise ValueError(key)
                (adapter/key).write_bytes(data)
        assert artifact_fingerprint(adapter)==meta['artifact_sha256']
        if Path('models/'+out).exists():raise FileExistsError(out)
        local=name=='grpo'
        relocated=dict(meta,checkpoint=str(adapter),original_checkpoint=meta['checkpoint'])
        merge('models/archive_sft' if local else m['model_id'],str(adapter),'models/'+out,None if local else m['revision'],relocated)

def validate_items(items):
    reference=load_config('references/gsm8k.json')
    assert len(items)==1319 and reference['status']=='complete'
    assert reference['items']==[dict(id=x['id'],question_sha256=_text_digest(x['question']),gold_sha256=_digest(x['gold'])) for x in items]

def evaluate(arm):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from src.pipeline import validate_selection
    for stage in ['sft','grpo']:validate_selection('configs/'+stage+'.yaml')
    for model in ['old','direct','goal']:
        assert Path('models',model,'merge_manifest.json').exists()
    cfg=load_config('configs/eval.yaml')
    validate_config(cfg)
    ds=load_config('configs/data.yaml')['gsm8k']
    df=pq.read_table(hf_hub_download(ds['repo'],ds['files']['test'],repo_type='dataset',revision=ds['revision']))
    items=[dict(id=f'test-{i}',question=r['question'],gold=r['answer'].rsplit('####',1)[1].strip()) for i,r in enumerate(df.to_pylist())]
    validate_items(items)
    path='models/'+arm
    identity=_identity(arm,path,None,None,'gsm8k','test')
    store=EvaluationStore(Path('followup')/arm,identity)
    rows=store.generate(items,lambda:_make_generator(path,None,None,cfg,'gsm8k'),cfg['batch_size'])
    write_json('followup/'+arm+'.json',rows)

def score():
    from src.stats import paired_comparison
    import numpy as np
    z={k:json.loads(Path('followup',k+'.json').read_text()) for k in ['old','direct','goal']}
    output={}
    for k,rows in z.items():
        assert len(rows)==1319 and all(r['model']==k and r['split']=='test' for r in rows)
        output[k]=sum(int(r['correct']) for r in rows)
    for k in ['old','direct']:
        x=paired_comparison(z[k],z['goal'])
        w,l=x['n01'],x['n10']
        sims=np.random.default_rng(0).multinomial(1319,np.array([w,l,1319-w-l])/1319,10000)
        x['ci95_pp']=np.quantile((sims[:,0]-sims[:,1])*100/1319,[.025,.975]).tolist()
        output['goal_minus_'+k]=x
    write_json(Path('followup/report.json').resolve(),output)
    print(output)
if __name__=='__main__':
    command=sys.argv[1]
    if command in ['old','direct','goal']:evaluate(command)
    elif command=='controls':controls()
    elif command=='score':score()
    else:raise ValueError(command)
