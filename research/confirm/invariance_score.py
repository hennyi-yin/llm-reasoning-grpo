from score import *
from invariance import build
def measure(rows,generated):
    assert [r['ID'] for r in rows]==[r['id'] for r in generated]
    answers=[to_decimal(last_boxed(x['text'])) for x in generated]
    results=[]
    for j in range(0,len(rows),5):
        c,x,y,u,v=answers[j:j+5]
        correct=[int(numeric_equal(a,r['Answer'])) for a,r in zip(answers[j:j+5],rows[j:j+5])]
        results.append([correct[0],sum(correct[1:3])/2,int(all(correct[1:3])),int(all(correct[3:])),int(None not in (x,y)),int(None not in (x,y) and x!=y),int(x is None or y is None)])
    return np.array(results)
def summary(z):
    return dict(clean=z[:,0].mean(),extra=z[:,1].mean(),both=z[:,2].mean(),control=z[:,3].mean(),flip_count=int(z[:,5].sum()),valid_pairs=int(z[:,4].sum()),missing=z[:,6].mean())
if __name__=='__main__':
    rows=build()
    if '--test' in sys.argv:
        fixture=[dict(id=r['ID'],text=chr(92)+'boxed{'+str(r['Answer'])+'}') for r in rows]
        assert summary(measure(rows,fixture))['both']==1
        fixture[1]['text']=''
        assert summary(measure(rows,fixture))['valid_pairs']==239
    else:
        out={}
        arms={k:measure(rows,load('invariance',k)) for k in ['main','removed','direct','added']}
        for name,z in arms.items():out[name]=summary(z)
        for a,b in [('main','removed'),('added','direct')]:
            x,y=arms[a],arms[b]
            out[a+'-'+b]=compare(x[:,0]-x[:,1],y[:,0]-y[:,1])
        Path('invariance_summary.json').write_text(json.dumps(out,indent=2))
