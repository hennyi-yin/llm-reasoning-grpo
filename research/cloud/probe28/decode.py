from stats28 import *
from collections import Counter
B=json.load(open('blind.json'));tags=open('tags.txt').read().split();assert len(B)==len(tags)==90
U={a:np.full(450,'OK') for a in A[:2]}
for (a,j,*_),t in zip(B,tags):U[a][j]=t
for a,u in U.items():
 print(a,Counter(u));print('by type',Counter(t[1] for t in u));print('by step',Counter(t[0] for t in u))
for cat in ['F','L','A','U','B','M','D','C','N','X','FR','LR','R']:
 def select(t):return (cat in t if len(cat)==1 and cat!='R' else (t[1] in 'UBMDC' and (cat=='R' or t[0]==cat[0])))
 d,s=[np.array(list(map(select,u)),int) for u in U.values()];print(cat,d.sum(),s.sum(),ci(s-d))
x,y=U.values();ok=(x!='XX')&(y!='XX');print('clean',ok.sum(),(x[ok]=='OK').sum(),(y[ok]=='OK').sum());print('only',Counter(y[x=='OK']),Counter(x[y=='OK']))
for j,((a,i,*_),tag) in enumerate(zip(B,tags)):
 print(j,L[i][0],a,tag,''.join(map(str,M[a][i])))
