from invariance_score import *
root=Path('phase2')
out={}
for arm in ['main','removed','direct','added']:
    f=root/f'invariance_{arm}.json'
    if not f.exists():continue
    y=json.load(open(f))
    data=build()
    p=[to_decimal(last_boxed(r['text'])) for r in y]
    v=np.array([int(t!=None) for t in p]).reshape(-1,5)
    ok=np.array([int(numeric_equal(t,d['Answer'])) for t,d in zip(p,data)]).reshape(-1,5)
    echo=[sum(numeric_equal(p[i+j],data[i]['Answer']) for j in [3,4]) for i in range(0,len(p),5)]
    out[arm]=dict(valid=v.sum(0).tolist(),right=ok.sum(0).tolist(),echo=sum(echo),both_echo=echo.count(2))
    print(arm,out[arm])
(root/'robust3.json').write_text(json.dumps(out,indent=2))
