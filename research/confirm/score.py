import sys,json,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,'../probe')
from run import inspect,last_boxed,to_decimal,numeric_equal,final_candidate

def load(ds,name):
    return json.load(open(ds+'_'+name+'.json'))
def compare(x,y):
    a=x-y
    vals,counts=np.unique(a,return_counts=True)
    samples=np.random.default_rng(1213).multinomial(len(a),counts/len(a),10000)@vals/len(a)
    return dict(pp=np.round(100*np.array([a.mean(),*np.quantile(samples,[.025,.975])]),3).tolist(),won=int(sum(a>0)),lost=int(sum(a<0)))
def summarize(ds,mode):
    data=json.load(open(ds+'.json'))
    n=len(data)
    high=load(ds,'sft_high')
    rows={'first':high[::2],'second':high[1::2],'low':load(ds,'sft_low'),'greedy':load(ds,'sft_greedy'),'base':load(ds,'base_greedy')}
    assert len({r['ID'] for r in data})==n
    ok={};cost={};flags={};lp={};stats={};pairs={}
    def summary(key):
        stats[key]=[int(sum(ok[key])),round(float(cost[key].mean()),2)]
    for key,z in rows.items():
        assert [r['id'] for r in z]==[r['ID'] for r in data]
        assert all(0<r['tokens']<=512 for r in z)
        if key in ('greedy','base'):
            assert all(len(r['lp'])==r['tokens'] for r in z)
            lp[key]=np.array([np.mean(r['lp']) for r in z])
        v=[to_decimal(last_boxed(r['text'])) for r in z]
        flags[key]=np.array([a is not None and bool(inspect(r['text'],a)[1]) for r,a in zip(z,v)])
        pred=v if mode=='strict' else [final_candidate(r['text'],numeric=True)[0] for r in z]
        ok[key]=np.array([int(numeric_equal(a,d['Answer'])) for d,a in zip(data,pred)])
        cost[key]=np.array([r['tokens'] for r in z])
        summary(key)
        stats[key]+=[sum(r['cut'] for r in z),int(flags[key].sum()),sum(a is None for a in pred)]
    def route(k,x,y,mask):
        ok[k]=np.where(mask,ok[y],ok[x])
        cost[k]=cost[x]+mask*cost[y]
        summary(k)
        pairs[k+'-'+x]=compare(ok[k],ok[x])
    route('retry','first','second',flags['first'])
    route('reverse','second','first',flags['second'])
    route('greedy_retry','greedy','first',flags['greedy'])
    mask=np.zeros(n,dtype=bool)
    mask[np.argsort(lp['greedy'],kind='stable')[:n//4]]=True
    route('switch','greedy','base',mask)
    rand=ok['greedy']+(ok['base']-ok['greedy'])*mask.mean()
    stats['random']=[round(float(sum(rand)),2),round(float(cost['greedy'].mean()+cost['base'].mean()*mask.mean()),2)]
    pairs['switch-random']=compare(ok['switch'],rand)
    for x,y in [('retry','low'),('retry','greedy'),('low','greedy'),('switch','base'),('greedy','base')]:
        pairs[x+'-'+y]=compare(ok[x],ok[y])
    with open(ds+'_'+mode+'.csv','w') as f:
        w=csv.writer(f);w.writerow(['id',*ok,'flag','route_base','sft_lp','base_lp'])
        w.writerows(zip([r['ID'] for r in data],*ok.values(),flags['first'],mask,lp['greedy'],lp['base']))
    return dict(n=n,stats=stats,pairs=pairs)
if __name__=='__main__':
    for ds in sys.argv[1:]:
        out={m:summarize(ds,m) for m in ['strict','auto']}
        Path(ds+'_summary.json').write_text(json.dumps(out,indent=2))
        print(ds,out['strict'],out['auto']['stats'])
