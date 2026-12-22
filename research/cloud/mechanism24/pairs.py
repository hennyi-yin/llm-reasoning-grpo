from audit import *
def ratio(n,d):
 return np.round(np.r_[n.sum()/d.sum(),np.quantile(n[B].sum(1)/d[B].sum(1),[.025,.975])]*100,3).tolist()
for a,b in [('base','archive_sft'),('direct','old')]:
 if a not in P or b not in P:continue
 x,y=P[a],P[b];nx=x.sum(1);ny=y.sum(1);s=nx>0;t=ny>0
 print(a,b,'delta pp',x.sum(),y.sum())
 for k in ['p1','p8','p32','vote','mixed','reward_mixed','cut','valid','relaxed','wrong_majority','first_eq']:
  print(k,ci(F[a][k]-F[b][k]))
 for u in [s&t,s&~t,~s&t,~s&~t]:
  print('overlap',u.sum(),nx[u].sum(),ny[u].sum(),(nx-ny)[u].sum())
 num=np.zeros(500);den=num.copy()
 for j in [0,1]:
  u=(x[:,j::2].sum(1)>0)&(y[:,j::2].sum(1)>0)
  num+=u*(x[:,1-j::2].mean(1)-y[:,1-j::2].mean(1));den+=u
 print('crossfit n mean',den.sum()/2,'gap',ratio(num,den),'contribution',ci(num/2))
 print('counts',[(k,int(((nx>=k)&(ny<k)).sum()),int(((nx<k)&(ny>=k)).sum())) for k in (1,2,4,8,16,24,31,32)])
 print('pp conditional numeric',*[round(100*F[m]['p1'].mean()/F[m]['valid'].mean(),3) for m in (a,b)])
if len(P)==4:
 x,y,z,w=[F[k]['p1'] for k in A];print('gains',ci(z-x),ci(w-y),'gap change',ci((z-w)-(x-y)))
 for u in [(x>0)&(y==0),(x>0)&(y>0),(x==0)&(y>0),(x==0)&(y==0)]:
  print('pre to post',u.sum(),*[round(float(k[u].mean()),4) for k in [x,y,z,w,z>0,w>0]],ci(u*(z-w)))
 with open('counts.csv','w') as f:
  out=csv.writer(f);out.writerow(['id']+A);out.writerows([[r[0]]+[sum(P[k][i]) for k in A] for i,r in enumerate(ids)])
