import json,math,numpy as np
from pathlib import Path
base=Path('evidence/goal/experiment/followup'); load=lambda k:json.loads((base/(k+'.json')).read_text()); report=load('report')
for k,j in [('goal','old'),('goal','direct'),('direct','old')]:
    a,b=load(k),load(j); assert len(a)==len(b)==1319
    d=np.array([int(x['correct'])-int(y['correct']) for x,y in zip(a,b)])
    w=int(sum(d>0)); l=int(sum(d<0)); n=len(d)
    p=2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)
    s=np.random.default_rng(0).multinomial(n,np.array([w,l,n-w-l])/n,10000)
    ci=np.quantile((s[:,0]-s[:,1])*100/n,[.025,.975]);print(k,j,w,l,d.mean()*100,p,ci)
    if k=='goal':
        rec=report['goal_minus_'+j];assert np.allclose(ci,rec['ci95_pp']) and math.isclose(p,rec['p_value'])
