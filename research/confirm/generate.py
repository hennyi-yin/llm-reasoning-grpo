import json,sys,hashlib
from pathlib import Path
from src.prompts import build_messages
if __name__=='__main__':
    from vllm import LLM,SamplingParams
    tag,arm=sys.argv[1:3]
    data=json.load(open(tag+'.json'))
    prompts=[build_messages((d['Body']+' '+d['Question']).strip()) for d in data]
    base=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
    engine=LLM(model=str(base if arm=='base' else Path('../merged').resolve()),dtype='bfloat16',generation_config='vllm',max_model_len=1024,max_num_seqs=128,gpu_memory_utilization=.55,enforce_eager=True,seed=12131,disable_log_stats=True)
    tok=engine.get_tokenizer()
    inputs=[tok.apply_chat_template(p,tokenize=False,add_generation_prompt=True) for p in prompts]
    for label,t,n in [('high',1.,2),('low',.3,1),('greedy',0.,1)]:
        if arm=='base' and label!='greedy':continue
        path=Path(f'{tag}_{arm}_{label}.json')
        if path.exists():continue
        params=SamplingParams(n=n,temperature=t,top_p=1.,top_k=-1,max_tokens=512,logprobs=0 if t==0 else None)
        outputs=engine.generate(inputs,params)
        rows=[]
        for d,r in zip(data,outputs,strict=True):
            assert len(r.outputs)==n
            for a in r.outputs:
                rows.append(dict(id=d['ID'],text=a.text,tokens=len(a.token_ids),cut=a.finish_reason=='length',lp=[round(v[k].logprob,5) for k,v in zip(a.token_ids,a.logprobs,strict=True)] if a.logprobs else None))
        path.with_suffix('.tmp').write_text(json.dumps(rows,ensure_ascii=False))
        path.with_suffix('.tmp').rename(path)
