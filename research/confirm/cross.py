from pathlib import Path
import json,sys
from src.prompts import build_messages
if __name__=='__main__':
    from vllm import LLM,SamplingParams
    root,name=sys.argv[1:]
    engine=LLM(model=str(Path(root)/name),dtype='bfloat16',generation_config='vllm',max_model_len=1536,max_num_seqs=128,gpu_memory_utilization=.55,enforce_eager=True,seed=12131,disable_log_stats=True)
    tok=engine.get_tokenizer()
    for tag in ['fresh','svamp']:
        path=Path(tag+'_'+name+'.json')
        if path.exists():continue
        data=json.load(open(tag+'.json'))
        prompts=[tok.apply_chat_template(build_messages((d['Body']+' '+d['Question']).strip()),tokenize=False,add_generation_prompt=True) for d in data]
        outputs=engine.generate(prompts,SamplingParams(temperature=0.,max_tokens=1024))
        rows=[]
        for d,r in zip(data,outputs,strict=True):
            a=r.outputs[0]
            rows.append(dict(id=d['ID'],text=a.text,tokens=len(a.token_ids),short=tok.decode(a.token_ids[:512],skip_special_tokens=True) if len(a.token_ids)>512 else None,cut=a.finish_reason=='length'))
        path.with_suffix('.tmp').write_text(json.dumps(rows,ensure_ascii=False))
        path.with_suffix('.tmp').rename(path)
