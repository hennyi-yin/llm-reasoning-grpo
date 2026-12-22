from score import *
def run(ds):
    data=json.load(open(ds+'.json'))
    results={}
    for size in (512,1024):
        ok={}; valid={};stats={}
        for arm in ['main','removed','direct','added']:
            rows=load(ds,arm)
            assert [r['id'] for r in rows]==[r['ID'] for r in data]
            assert all(0<r['tokens']<=1024 and (r['short'] is not None)==(r['tokens']>512) for r in rows)
            texts=[r['short'] if size==512 and r['short']!=None else r['text'] for r in rows]
            pred=[to_decimal(last_boxed(t)) for t in texts]
            ok[arm]=np.array([int(numeric_equal(x,d['Answer'])) for x,d in zip(pred,data)])
            valid[arm]=np.array([v is not None for v in pred])
            stats[arm]=dict(correct=int(sum(ok[arm])),valid=int(sum(valid[arm])),cut=sum(r['tokens']>size or r['cut'] for r in rows),mean_tokens=round(float(np.mean([min(r['tokens'],size) for r in rows])),2))
        common=np.logical_and.reduce(list(valid.values()))
        delta={}
        for a,b in [('removed','main'),('direct','added'),('removed','direct'),('main','added'),('direct','main')]:
            delta[a+'-'+b]=dict(all=compare(ok[a],ok[b]),common=compare(ok[a][common],ok[b][common]) if common.any() else None)
        results[size]=dict(stats=stats,common=int(sum(common)),delta=delta)
        with open(f'{ds}_cross{size}.csv','w') as out:
            w=csv.writer(out);w.writerow(['id',*ok,'common']);w.writerows(zip([r['ID'] for r in data],*ok.values(),common))
    Path(ds+'_cross_summary.json').write_text(json.dumps(results,indent=2))
    print(ds,results[512]['stats'])
if __name__=='__main__':
    for ds in ['svamp','fresh']:run(ds)
