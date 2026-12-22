def intervene(arm,llm,tok,data,prompts,target):
    if arm not in ['direct','old']: return
    from vllm import SamplingParams
    import gzip,json
    from src.rewards import correctness_reward,format_reward
    prompts=[tok.encode(p,add_special_tokens=False) for p in prompts]
    assert max(map(len,prompts))<=512
    for source in ['none','base','archive_sft']+(['fixed8','fixed1'] if arm=='old' else []):
        pre=[[] for _ in data]
        if source.startswith('fixed'):
            cue=tok.encode("Let's break down the problem step by",add_special_tokens=False)
            assert len(cue)==8
            pre=[cue[:int(source[-1])]]*len(data)
        elif source!='none':
            z=[]
            for i in range(0,500,50):
                with gzip.open(target/f'{source}-{i:03}.json.gz') as f:z+=json.load(f)['rows']
            assert [r['id'] for r in z]==[x['id'] for x in data]
            pre=[tok.encode(r['samples'][0][5],add_special_tokens=False)[:8] for r in z]
        q=[dict(prompt_token_ids=p+t) for p,t in zip(prompts,pre,strict=True)]
        params=[SamplingParams(temperature=0,top_p=1,top_k=-1,n=1,max_tokens=1024-len(t)) for t in pre]
        out=llm.generate(q,params,use_tqdm=False)
        rows=[]
        for t,x,y in zip(pre,data,out,strict=True):
            o=y.outputs[0]; txt=tok.decode(t+list(o.token_ids),skip_special_tokens=True)
            rows.append(dict(id=x['id'],tokens=t,prefix=tok.decode(t),text=txt,length=len(t)+len(o.token_ids),finish=o.finish_reason,correct=int(correctness_reward([txt],[x['gold']])[0]),fmt=int(format_reward([txt])[0]>0)))
        with open(target/f'cue-{arm}-{source}.meta','w') as f:json.dump(rows,f)
        print('CUE',arm,source,sum(r['correct'] for r in rows),len(rows))
