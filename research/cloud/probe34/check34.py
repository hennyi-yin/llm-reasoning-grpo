from common import *
V=json.load(open('scores'+sys.argv[1]+'.json'));G={x['id']:int(x['gold']) for x in Q}
for a,w in V.items():
 J=[i for i in w if i[:2]=='18' and i[-1] in '23' and not w[i][0]];print(a,'dozen',len(J),sum(to_decimal(w[i][5])==12*G[i] for i in J),[i for i in sorted(J) if to_decimal(w[i][5])!=12*G[i]])
D,O=[np.loadtxt(a+'.tab',int).reshape(24,6,-1).sum(1) for a in A[:2]]
for drop in [[],[18],[11,15,23],[11,15,18,23]]:
 d=np.delete(D-O,drop,axis=0);n=len(d);b=np.random.default_rng(3401).integers(n,size=(10000,n));print('exclude',drop)
 for z,m in [(d[:,0]-d[:,1],24),(d[:,2]-d[:,3],12),(-d[:,4],24)]:print(z.sum(),np.round(np.quantile(z[b].sum(1)*100/(n*m),[.025,.975]),2))
