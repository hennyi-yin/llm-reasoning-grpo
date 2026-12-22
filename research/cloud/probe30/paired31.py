from common import *
R=json.load(open('trace.json'))
for k in (30,28,26,29,25):
 D,S=[{x[2]:x for x in R if x[:2]==[k,a]} for a in A[:2]];assert D.keys()==S.keys()
 d,s=[np.array([r[i][4:9] for i in sorted(D)]) for r in [D,S]];z=d[:,0]-s[:,0];u=z-s[:,1];w=z-d[:,1]*0-s[:,1]+d[:,1];print(k,'discord',sum(z>0),sum(z<0),'only hit eq',s[z>0,1:3].sum(0),d[z<0,1:3].sum(0),'resid',sum(u),sum(w),'CI',np.round(np.quantile(np.random.default_rng(31).choice(u,(10000,len(u))).mean(1),[.025,.975])*100,2))
