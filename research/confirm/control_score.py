from check3 import *
k={}
for mode in ('plain','ask','generic'):
    if not (root/f'svamp_{mode}_main.json').exists(): continue
    p,x,s=measure_output('svamp',mode+'_main')
    k[mode]=x
    print(mode,s)
t=list(csv.DictReader(open('gcp-results/svamp_patterns.csv')))
d=read('svamp.json')
assert [r['id'] for r in t]==[r['ID'] for r in d]
res={}
for a,b in [('ask','plain'),('ask','generic'),('generic','plain')]:
    if a not in k or b not in k:continue
    x,y=k[a],k[b]
    for name,fn in [('all',lambda r:True),('clean',lambda r:r['extra']=='0' and r['ops']=='1' and r['missing']=='0'),('extra',lambda r:r['extra']=='1' and r['ops']=='1' and r['missing']=='0'),('rest',lambda r:r['ops']!='1' or r['missing']!='0')]:
        mask=np.array([fn(r) for r in t])
        res[a+'-'+b+'-'+name]=[int(mask.sum()),int(x[mask].sum()),int(y[mask].sum()),compare(x[mask],y[mask])]
(root/'control.json').write_text(json.dumps(res,indent=2))
