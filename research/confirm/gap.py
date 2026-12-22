import csv,json,numpy as np
from pathlib import Path
root=Path('gcp-results')
rows=list(csv.DictReader(open(root/'svamp_patterns.csv')))
rows=[x for x in rows if x['ops']=='1' and x['missing']=='0']
for r in rows:r['kind']=r['kind'].replace('Divison','Division')
def gap(rows,arm,other,standardize):
    rng=np.random.default_rng(1213)
    result=np.zeros(10001)
    kinds=sorted(set(r['kind'] for r in rows)) if standardize else ['all']
    for kind in kinds:
        z=[r for r in rows if kind=='all' or r['kind']==kind]
        for e in [0,1]:
            ds=[int(r[arm])-int(r[other]) for r in z if int(r['extra'])==e]
            vals,c=np.unique(ds,return_counts=True)
            draws=rng.multinomial(len(ds),c/len(ds),10000)@vals/len(ds)
            result+=len(z)/len(rows)*(2*e-1)*np.r_[np.mean(ds),draws]
    return np.round(100*np.r_[result[0],np.quantile(result[1:],[.025,.975])],3).tolist()
res={}
for k,z in [('all',rows),('valid',[r for r in rows if r['valid']=='1'])]:
    res[k]={}
    for a,b in [('direct','main'),('removed','main'),('direct','added'),('base','sft')]:
        res[k][a+'-'+b]=[gap(z,a,b,std) for std in [False,True]]
print(res)
(root/'gap.json').write_text(json.dumps(res,indent=2))
