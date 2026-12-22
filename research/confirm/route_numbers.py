from score import *
from decimal import Decimal
import re
root=Path('gcp-results')
def numbers(question):
    q=re.sub(r'(?<=\d),(?=\d{3}\b)','',question)
    return set(map(Decimal,re.findall(r'\d+(?:\.\d+)?',q)))
def run(ds):
    data=json.load(open(ds+'.json'))
    small=np.array([len(numbers(r['Body']+' '+r['Question']))<=2 for r in data])
    rows={m:json.load(open(root/f'{ds}_{m}.json')) for m in ('main','direct')}
    out={}
    for budget in (512,1024):
        stats={}
        for m,z in rows.items():
            assert [r['id'] for r in z]==[r['ID'] for r in data]
            texts=[(r['short'] or r['text']) if budget==512 else r['text'] for r in z]
            stats[m]=(np.array([int(numeric_equal(last_boxed(t),q['Answer'])) for t,q in zip(texts,data)]),np.array([min(t['tokens'],budget) for t in z]))
        (a,ac),(b,bc)=stats.values()
        hit=np.where(small,a,b);cost=np.where(small,ac,bc)
        def delta(a,ac,b,bc,hit,cost):
            p=(cost.mean(-1)-ac.mean(-1))/(bc.mean(-1)-ac.mean(-1))
            return (hit-a).mean(-1)-p*(b-a).mean(-1)
        vals=[a,ac,b,bc,hit,cost]
        rng=np.random.default_rng(1213)
        boots=[]
        for _ in range(100):
            idx=rng.integers(len(a),size=(100,len(a)))
            boots.extend(delta(*[x[idx] for x in vals]))
        effect=delta(*vals)
        out[budget]=dict(n=len(a),small=int(small.sum()),small_correct=[int(x[small].sum()) for x in (a,b)],correct=[int(x.sum()) for x in (a,b,hit)],tokens=[round(float(x.mean()),2) for x in (ac,bc,cost)],vs_direct=compare(hit,b),random_correct_expected=round(float(hit.sum()-len(a)*effect),2),vs_random_pp=np.round(100*np.array([effect,*np.quantile(boots,[.025,.975])]),3).tolist())
        if budget==512:
            with open(root/f'{ds}_routing.csv','w') as f:
                w=csv.writer(f);w.writerow(['id','use_main','main_correct','direct_correct','chosen_correct','tokens'])
                w.writerows(zip([q['ID'] for q in data],small,a,b,hit,cost))
    print(ds,out)
    return out
if __name__=='__main__':
    (root/'routing.json').write_text(json.dumps({k:run(k) for k in ['svamp','fresh']},indent=2))
