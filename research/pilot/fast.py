import json,sys
from pathlib import Path
from src.prompts import build_messages
if __name__=='__main__':
    from vllm import LLM,SamplingParams
    arm=sys.argv[1]
    assert arm in ('base','sft')
    base=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
    data=json.load(open('questions.json'))
    engine=LLM(model=str(base if arm=='base' else Path('../merged').resolve()),dtype='bfloat16',generation_config='vllm',max_model_len=1024,max_num_seqs=128,gpu_memory_utilization=.55,enforce_eager=True,seed=1213+int(arm=='sft'),disable_log_stats=True)
    prompts=[engine.get_tokenizer().apply_chat_template(build_messages(d['question']),tokenize=False,add_generation_prompt=True) for d in data.values()]
    params=[SamplingParams(n=8,temperature=1.,top_p=1.,top_k=-1,max_tokens=512) for j in range(len(data))]
    outputs=engine.generate(prompts,params)
    rows=[]
    for i,r in zip(data,outputs,strict=True):
        assert len(r.outputs)==8
        for t in r.outputs:
            rows.append(dict(id=int(i),gold=data[i]['answer'].split('####')[-1].strip(),text=t.text,tokens=len(t.token_ids),cut=t.finish_reason=='length'))
    Path(arm+'_vllm.json').write_text(json.dumps(rows,ensure_ascii=False))
