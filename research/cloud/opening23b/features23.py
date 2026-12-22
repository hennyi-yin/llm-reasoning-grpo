from audit23 import *
import numpy as np
for k,j in [('goal','old'),('goal','direct'),('old','direct')]:
    a,b=out[k],out[j]; print(k,j)
    for col in [2,3]:
        x=np.array([int(u[col])-int(v[col]) for u,v in zip(a,b)])
        rng=np.random.default_rng(0); y=np.concatenate([rng.choice(x,(500,len(x))).mean(1) for _ in range(20)])
        print(col,x.mean(),*np.quantile(y,[.025,.975]))
    for cond in [True,False]:
        pairs=[(u[0],v[0]) for u,v in zip(a,b) if (u[2]==v[2])==cond];print('eq match',cond,len(pairs),np.sum(pairs,axis=0))
for arm,rows in out.items():
    print(arm,'n firstEQ, mean tokens, median tokens',sum(r[2] for r in rows),np.mean([r[3] for r in rows]),np.median([r[3] for r in rows]))
