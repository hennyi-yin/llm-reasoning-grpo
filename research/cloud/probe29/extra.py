from stats import *
from decimal import Decimal
Z={};C={};T={}
for a,d in V.items():
 T[a]=tab(d);v=[]
 for j,(_,b,c,t,r,h) in enumerate(P):
  q=[]
  for k,(n,m) in enumerate([(b,b*c*r),(c,b*c*r),(c,c*c*r),(1,b*c*r)]):
   p=[d[f'p{j}-{k}{w}'] for w in (0,1)];x,y=[Decimal(z[5]) if z[5]!='NA' else None for z in p];q.append([int(n>1 and x==m//n+h),int(y==(m//n+h)*t),int(x==m+h),int(y==m*t//n+h),p[0][2],p[1][2]])
  v.append(q)
 Z[a]=np.array(v);print(a,'multi one',Z[a][:,:3].sum((0,1)),Z[a][:,3].sum(0));C[a]=Z[a][:,:3,0].mean(1)
for a,b in [('old','direct'),('archive_sft','base')]:
 if a not in Z or b not in Z:continue
 print(a,'divide',ci(C[a]-C[b]),'fixed',ci(Z[a][:,3,1]-Z[b][:,3,1]));print('by template no change',[(int(Z[b][j::6,:3,2].sum()),int(Z[a][j::6,:3,2].sum())) for j in range(6)])
 z=T[a]['guided']-T[a]['raw'];y=T[b]['guided']-T[b]['raw'];print('guided vs raw',ci(z),ci(y),ci(z-y));print('stable',ci(T[b]['repeat']-T[a]['repeat']))
B=json.load(open('blind.json'))[0];tags=open('tags.txt').read().replace(' ','');print(len(tags));
for code in 'SOA':
 D={a:np.array([int(any(t==code and row[:2]==[a,i] for row,t in zip(B,tags))) for i,*_ in L]) for a in A[:2]};print(code,ci(D['old']-D['direct']))
 for a,h in D.items():
  print(a,h.sum(),*[int(h@T[a][k]) for k in ['repeat','pad','scope','full','guided']])
