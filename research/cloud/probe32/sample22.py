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
    data=json.load(open(Path.home()/"cases.json"))
    assert len(data)==len({x['id'] for x in data})==480
    m=memory_decision()
    model=pinned_local_model(m['model_id'],m['revision']) if arm=='base' else 'models/'+arm
    llm=LLM(model=model,dtype='bfloat16',max_model_len=1536,max_num_seqs=120,gpu_memory_utilization=.78,seed=42,generation_config='vllm',disable_log_stats=True)
    tok=llm.get_tokenizer()
    prompts=[tok.apply_chat_template(build_messages(x['question']),tokenize=False,add_generation_prompt=True) for x in data]
    target=Path.home()/'data22'
    target.mkdir(exist_ok=True)
    fp=hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    print('START',arm,fp,vllm.__version__,time.time())
    for i in range(0,len(data),120):
        path=target/f'{arm}-{i:03}.json.gz'
        args=SamplingParams(n=1,temperature=0,top_p=1.,top_k=-1,max_tokens=1024,seed=0)
        if True:
            if i % 600 == 0:
                buf=llm.generate(prompts[i:i+600],args,use_tqdm=False)
            outputs=buf[i%600:i%600+120]
        else:
            outputs=llm.generate(prompts[i:i+120],args,use_tqdm=False)
        rows=[]
        for x,y in zip(data[i:i+120],outputs,strict=True):
            z=y.outputs[0];s=z.text
            rows.append(dict(id=x['id'],text=s,n=len(z.token_ids),stop=z.finish_reason,score=int(correctness_reward([s],[x['gold']])[0])))
        with gzip.open(str(path)+'.tmp','wt') as out:json.dump(dict(prompts=fp,arm=arm,rows=rows),out)
        os.replace(str(path)+'.tmp',path);print('DONE',arm,i+len(rows),time.time())
    data=json.load(open(Path.home()/"extra.json"))
    prompts=[tok.apply_chat_template(build_messages(x['question']),tokenize=False,add_generation_prompt=True) for x in data]
    target=Path.home()/'data22'
    target.mkdir(exist_ok=True)
    fp=hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    print('START',arm,fp,vllm.__version__,time.time())
    for i in range(0,len(data),120):
        path=target/f'{arm}-{i:03}.extra.meta'
        args=SamplingParams(n=1,temperature=0,top_p=1.,top_k=-1,max_tokens=1024,seed=0)
        if True:
            if i % 600 == 0:
                buf=llm.generate(prompts[i:i+600],args,use_tqdm=False)
            outputs=buf[i%600:i%600+120]
        else:
            outputs=llm.generate(prompts[i:i+120],args,use_tqdm=False)
        rows=[]
        for x,y in zip(data[i:i+120],outputs,strict=True):
            z=y.outputs[0];s=z.text
            rows.append(dict(id=x['id'],text=s,n=len(z.token_ids),stop=z.finish_reason,score=int(correctness_reward([s],[x['gold']])[0])))
        with gzip.open(str(path)+'.tmp','wt') as out:json.dump(dict(prompts=fp,arm=arm,rows=rows),out)
        os.replace(str(path)+'.tmp',path);print('DONE',arm,i+len(rows),time.time())
if __name__=='__main__': main(sys.argv[1])
