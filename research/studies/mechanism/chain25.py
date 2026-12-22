from transfer25 import *
for split in ['train','test']:
 for cutoff in [10,2]:
  rows=[]
  for key,r in D.items():
   if not key.startswith(split):continue
   q=set(nums(r['q']));g=to_decimal(r['a'].split('####')[-1].strip())
   if g is None or g<cutoff or g in q:continue
   steps=re.findall(r'<<([^<>]+)=([^<>]+)>>',r['a'])
   z=[(set(nums(a)),nums(b)) for a,b in steps]
   z=[(s,v[0]) for s,v in z if len(v)==1]
   if not z or z[-1][1]!=g:continue
   # Choose the first novel value with downstream use and the first later result using it.
   pairs=[(v,w) for i,(s,v) in enumerate(z) if v>=cutoff and v not in q|{g} for t,w in z[i+1:] if v in t and w>=cutoff and w not in q|{v,g}]
   if not pairs:continue
   v,w=pairs[0];x=[]
   for m in 'dg':
    y,t=r[m];a=rhs(t);j=a.index(v) if v in a else len(a)
    x.append([y,int(v in a),int(w in a[j+1:]),int(w in a)])
   rows.append(x)
  A=np.array(rows);p=A[:,0]-A[:,1];h=(A[:,:,1].sum(1)==2)
  print(split,cutoff,len(rows),A.sum(0).tolist(),[ci(x) for x in p.T])
  print('shared',sum(h),A[h].sum(0).tolist(),[ci(x) for x in p[h].T])
  for j in (2,3):
   t=h&(A[:,:,j].sum(1)==2)
   print('both',j,sum(t),A[t,:,0].sum(0),ci(p[t,0]))
