from extra33 import *
d=read('old')[0]
for f in range(5):
 W=[i for i in I if family(i)==f and i[-2]==i[-1] and not ok('old',i) and ok('old',flip(i,2)) and ok('direct',i) and ok('direct',flip(i,2))];print(f,len(W))
 if W:
  i=W[0];print(i,H[i],G[i]);print(d[i]['text'][:470]);print(d[flip(i,2)]['text'][:330])
