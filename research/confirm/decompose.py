from score import *
from collections import defaultdict
out={}
for ds in ['fresh','svamp']:
    data=json.load(open(ds+'.json'))
    for budget in [512,1024]:
        d={}
        for name in ('main','direct','removed','added','base_greedy','sft_greedy'):
            f=Path('gcp-results')/(ds+'_'+name+'.json')
            if not f.exists() or (budget==1024 and '_' in name):continue
            d[name]=[]
            for r,g in zip(json.load(open(f)),data,strict=True):
                t=(r.get('short') or r['text']) if budget==512 else r['text']
                v=to_decimal(last_boxed(t))
                d[name].append((v is not None,int(numeric_equal(v,g['Answer']))))
        for a,b in [('removed','main'),('direct','added'),('direct','removed'),('direct','base_greedy'),('main','sft_greedy'),('direct','main')]:
            if not {a,b}<=set(d):continue
            groups=defaultdict(list)
            for (va,x),(vb,y) in zip(d[a],d[b]):
                groups[str(int(va))+str(int(vb))].append(x-y)
            z={k:[len(v),sum(v),v.count(1),v.count(-1)] for k,v in groups.items()}
            out[f'{ds}-{budget}-{a}-{b}']=z
            if budget==512:print(ds,a,b,z['11'][:2],z.get('10',[0,0])[:2],z.get('01',[0,0])[:2])
Path('gcp-results/decomposition.json').write_text(json.dumps(out,indent=2))
