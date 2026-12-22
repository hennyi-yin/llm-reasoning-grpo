from score import *
from collections import Counter
from statistics import mean
out={}
for ds in ['fresh','svamp']:
    data=json.load(open(ds+'.json'))
    for tag in ['sft_high','sft_low','sft_greedy','base_greedy','main','removed','direct','added']:
        path=Path('gcp-results')/(ds+'_'+tag+'.json')
        if not path.exists():continue
        rows=json.load(open(path))
        assert [r['id'] for r in rows]==[d['ID'] for d in data for _ in range(2 if tag=='sft_high' else 1)]
        assert all(0<r['tokens']<=(1024 if '_' not in tag else 512) for r in rows)
    for budget in [512,1024]:
        models=['main','removed','direct','added']
        if budget==512:models+=['sft_greedy','base_greedy']
        dataout=out[ds+str(budget)]={}
        for method in ['strict','auto']:
            scores={};info={}
            for key in models:
                path=Path('gcp-results')/(ds+'_'+key+'.json')
                if not path.exists():continue
                rows=json.load(open(path))
                texts=[(r.get('short') or r['text']) if budget==512 else r['text'] for r in rows]
                answers=[to_decimal(last_boxed(t) if method=='strict' else final_candidate(t,numeric=True)[0]) for t in texts]
                scores[key]=np.array([int(numeric_equal(a,d['Answer'])) for a,d in zip(answers,data,strict=True)])
                info[key]=[int(scores[key].sum()),sum(a is None for a in answers),round(mean(min(budget,r['tokens']) for r in rows),2)]
            diff={}
            for a,b in [('removed','main'),('direct','added'),('removed','direct'),('main','added'),('direct','main'),('removed','base_greedy'),('direct','base_greedy'),('main','sft_greedy')]:
                if a in scores and b in scores:diff[a+'-'+b]=compare(scores[a],scores[b])
            dataout[method]=dict(summary=info,diff=diff)
            if method=='strict':print(ds,budget,info,diff.get('removed-main'))
Path('gcp-results/verified.json').write_text(json.dumps(out,indent=2))
