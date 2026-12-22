import sys,json,gzip,time,hashlib,os
from pathlib import Path
from src.data import load_items
from src.training import pinned_local_model,memory_decision
from src.prompts import build_messages
from src.extract import last_boxed,to_decimal
from src.rewards import correctness_reward,format_reward

def main(arm):
    import torch,vllm
    from vllm import LLM,SamplingParams
    assert torch.cuda.is_bf16_supported()
    data=load_items('gsm8k','dev')
    assert len(data)==len({x['id'] for x in data})==500
    m=memory_decision()
    model=pinned_local_model(m['model_id'],m['revision']) if arm=='base' else 'models/'+arm
    llm=LLM(model=model,dtype='bfloat16',max_model_len=1536,max_num_seqs=512,gpu_memory_utilization=.78,seed=42,generation_config='vllm',disable_log_stats=True)
    tok=llm.get_tokenizer()
    prompts=[tok.apply_chat_template(build_messages(x['question']),tokenize=False,add_generation_prompt=True) for x in data]
    target=Path.home()/'data22'
    target.mkdir(exist_ok=True)
    fp=hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    print('START',arm,fp,vllm.__version__,time.time())
    for i in range(0,500,50):
        path=target/f'{arm}-{i:03}.json.gz'
        if path.exists():continue
        args=[SamplingParams(n=32,temperature=1.0,top_p=1.,top_k=-1,max_tokens=512,seed=420000+j*100) for j in range(i,i+50)]
        outputs=llm.generate(prompts[i:i+50],args,use_tqdm=False)
        rows=[]
        for x,y in zip(data[i:i+50],outputs,strict=True):
            assert len(y.outputs)==32
            texts=[z.text for z in y.outputs]
            scores=correctness_reward(texts,[x['gold']]*32)
            fmt=format_reward(texts)
            samples=[]
            for z,c,f in zip(y.outputs,scores,fmt,strict=True):
                a=to_decimal(last_boxed(z.text))
                samples.append([int(c),int(f>0),len(z.token_ids),z.finish_reason,None if a is None else str(a.normalize()),z.text])
            rows.append(dict(id=x['id'],question=x['question'],gold=x['gold'],samples=samples))
        tmp=path.with_suffix('.part')
        with gzip.open(tmp,'wt',compresslevel=3) as g:json.dump(dict(arm=arm,prompts=fp,rows=rows),g)
        os.replace(tmp,path)
        print('DONE',arm,i+50,time.time(),sum(s[0] for r in rows for s in r['samples']))
    if arm in ['direct','old']:
        try:
            from prefill22 import intervene
            intervene(arm,llm,tok,data,prompts,target)
        except Exception:
            import traceback
            traceback.print_exc()
if __name__=='__main__':main(sys.argv[1])
