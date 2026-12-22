from score import *
from switch import build
root=Path('phase2')
data=build()
assert data==json.load(open('switch.json'))
scores={}
result={}
for arm in ['main','direct']:
    for how in ['plain','ask','generic']:
        name=how+'_'+arm
        path=root/('switch_'+name+'.json')
        if not path.exists():continue
        y=json.load(open(path))
        assert [r['ID'] for r in data]==[r['id'] for r in y]
        pred=[to_decimal(last_boxed(r['text'])) for r in y]
        assert all(0<x['tokens']<=512 for x in y)
        pairs=[]
        for i in range(0,len(pred),2):
            a,b=pred[i:i+2]
            c,d=[t['Answer'] for t in data[i:i+2]]
            x,z=numeric_equal(a,c),numeric_equal(b,d)
            pairs.append([x,z,x and z,a==b and (x or z),None in (a,b),a==b and a!=None])
        v=np.array(pairs,dtype=int)
        scores[name]=v[:,2]
        result[name]=dict(counts=v.sum(0).tolist(),order_match=v[np.arange(len(v))%4<2].sum(0).tolist(),order_reverse=v[np.arange(len(v))%4>=2].sum(0).tolist(),cut=sum(r['cut'] for r in y),tokens=round(float(np.mean([r['tokens'] for r in y])),1))
    if 'ask_'+arm in scores:result[arm]=compare(scores['ask_'+arm],scores['plain_'+arm])
    if 'generic_'+arm in scores:result[arm+'-control']=compare(scores['ask_'+arm],scores['generic_'+arm])
if 'plain_direct' in scores:result['direct-main']=compare(scores['plain_direct'],scores['plain_main'])
print(result)
(root/'switch_summary.json').write_text(json.dumps(result,indent=2))
