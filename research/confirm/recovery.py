from score import *
from collections import Counter
root=Path('gcp-results')
report={}
for ds in ['fresh','svamp']:
    data=json.load(open(ds+'.json'))
    n=len(data)
    types=['base_greedy','sft_greedy','main','removed','direct','added']
    z={k:json.load(open(root/f'{ds}_{k}.json')) for k in types}
    assert all([r['id'] for r in a]==[d['ID'] for d in data] for a in z.values())
    def val(r):return to_decimal(last_boxed(r.get('short') or r['text']))
    v={k:[val(r) for r in a] for k,a in z.items()}
    y={k:np.array([int(numeric_equal(t,r['Answer'])) for t,r in zip(a,data)]) for k,a in v.items()}
    b,s,m,r,d,a=y.values()
    output=report[ds]={}
    for label,mask in [('all',np.ones(n,bool)),('all_numeric',np.array([all(t is not None for t in col) for col in zip(*v.values())])),('complete',np.array([all(t is not None for t in col) for col in zip(*v.values())]) & np.array([all(not t['cut'] and t['tokens']<=512 for t in col) for col in zip(*z.values())]))]:
        sub=output[label]={}
        for i,j in [(1,1),(1,0),(0,1),(0,0)]:
            f=(b==i)&(s==j)&mask
            sub[str(i)+str(j)]=[int(f.sum()),*[int(t[f].sum()) for t in [m,r,d,a]],int((f&(r>m)).sum()),int((f&(r<m)).sum())]
        sub['both_switches']=int((mask&(r>m)&(d>a)).sum())
        sub['reverse_both']=int((mask&(r<m)&(d<a)).sum())
        sub['original_flip']=int((mask&(r>m)&(d>a)&(b>s)).sum())
    with open(root/f'{ds}_recovery.csv','w') as f:
        w=csv.writer(f);w.writerow(['id',*types,*['value_'+k for k in types]])
        w.writerows(zip([t['ID'] for t in data],*y.values(),*v.values()))
    for budget in [512,1024]:
        def read(k):
            return [to_decimal(last_boxed(t['text'])) for t in z[k]] if budget==1024 else v[k]
        original=read('direct')
        missing=np.array([v is None for v in original])
        orig=np.array([int(numeric_equal(t,x['Answer'])) for t,x in zip(original,data)])
        sub=output['fallback'+str(budget)]={'no_numeric':int(sum(missing)),'direct':int(sum(orig))}
        for k in ['main','added','sft_greedy','removed']:
            if k=='sft_greedy' and budget==1024:continue
            alt=np.array([int(numeric_equal(t,x['Answer'])) for t,x in zip(read(k),data)])
            p=np.where(missing,alt,orig)
            sub[k]=[int(sum(p)),round(sum(min(t['tokens'],budget) for f,t in zip(missing,z[k]) if f)/n,2),compare(p,orig)['pp']]
    print(ds,output['all'],output['complete'],output['fallback512'],output['fallback1024'])
(root/'recovery.json').write_text(json.dumps(report,indent=2))
