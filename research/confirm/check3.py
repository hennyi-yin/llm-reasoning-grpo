from invariance_score import *
root=Path('phase2')
def read(p):return json.loads(Path(p).read_text())
def measure_output(ds,arm):
    d=read(ds+'.json')
    rows=read(root/(ds+'_'+arm+'.json'))
    assert [r['id'] for r in rows]==[r['ID'] for r in d]
    assert all(0<r['tokens']<=(1024 if ds=='bridge' else 512) for r in rows)
    a=[to_decimal(last_boxed(r['text'])) for r in rows]
    ok=np.array([int(numeric_equal(p,r['Answer'])) for p,r in zip(a,d)])
    return a,ok,dict(correct=int(ok.sum()),missing=a.count(None),mean=round(float(np.mean([r['tokens'] for r in rows])),2),cut=sum(r['cut'] for r in rows))
report={}
for arm in ['main','removed','direct','added']:
    if not (root/f'bridge_{arm}.json').exists():continue
    a,ok,s=measure_output('bridge',arm)
    old={r['id']:to_decimal(last_boxed(r['text'])) for ds in ['fresh','svamp'] for r in read('gcp-results/'+ds+'_'+arm+'.json')}
    d=read('bridge.json')
    b=[old[r['ID']] for r in d]
    s.update(l4=sum(numeric_equal(p,r['Answer']) for p,r in zip(b,d)),same=sum(x==y and x!=None for x,y in zip(a,b)),valid=sum(None not in (x,y) for x,y in zip(a,b)))
    report[arm]=s
    if (root/f'invariance_{arm}.json').exists():
        rows=read(root/f'invariance_{arm}.json')
        z=measure(build(),rows)
        s['synthetic']=summary(z)
        s['op']=[np.round(v.mean(0)[:4],4).tolist() for v in np.split(z,4)]
        s['cut_synth']=sum(r['cut'] for r in rows)
    for ds in ['svamp','fresh']:
        if not (root/f'{ds}_ask_{arm}.json').exists():continue
        _,x,u=measure_output(ds,'plain_'+arm)
        _,y,v=measure_output(ds,'ask_'+arm)
        s[ds]=dict(plain=u,ask=v,change=compare(y,x))
        if ds=='svamp':
            t=list(csv.DictReader(open('gcp-results/svamp_patterns.csv')))
            assert [r['id'] for r in t]==[r['ID'] for r in read('svamp.json')]
            for e in ['0','1']:
                mask=np.array([r['ops']=='1' and r['missing']=='0' and r['extra']==e for r in t])
                s[ds][e]=[int(x[mask].sum()),int(y[mask].sum()),compare(y[mask],x[mask])]
(root/'checks.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 for k,r in report.items():print(k,{a:b for a,b in r.items() if a!='op'})
