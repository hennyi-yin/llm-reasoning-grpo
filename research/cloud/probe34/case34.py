from common import *
V=json.load(open('scores4.json'));I=sorted(V['direct']);H={x['id']:x for x in Q}
for a in A:
 C=np.array([V[a][i][1] for i in I]).reshape(24,6,2,5);print(a,C[:,:,0,0].sum()+C[:,:,1,1].sum(),C[:,:,0,1].sum()+C[:,:,1,0].sum())
for a,b in [('old','direct'),('direct','old')]:
 d=read(a)[0]
 for i in I:
  if i[-3:]!='000':continue
  j=i[:-2]+'10';
  if not V[a][i][0] and V[a][j][0] and V[b][i][0] and V[b][j][0]:print(a,i,H[i],d[i]['text'][:330],d[j]['text'][:300]);break
