from audit import *
for a in P:
 x=P[a].sum(1)
 print(a,'bins 0,1-3,4-7,8-15,16-23,24-30,31-32',np.histogram(x,[0,1,4,8,16,24,31,33])[0])
 print('k8: none,mixed,all',np.round([1-F[a]['p8'].mean(),F[a]['mixed'].mean(),F[a]['p8'].mean()-F[a]['mixed'].mean()],5))
if len(P)!=4:quit()
x,y,z,w=[P[a] for a in A]
for lo,hi in [(-16,-4),(-3,3),(4,16)]:
 mass=np.zeros(500);n=mass.copy();pre=n.copy();post=n.copy()
 for j in range(2):
  delta=(x[:,j::2]-y[:,j::2]).sum(1)
  pick=(lo<=delta)&(delta<=hi)
  n+=pick*.5
  pre+=pick*(x[:,1-j::2]-y[:,1-j::2]).mean(1)/2
  post+=pick*(z[:,1-j::2]-w[:,1-j::2]).mean(1)/2
 print('pre-gap bin',lo,hi,'n',n.sum(),'pre contribution',ci(pre),'post contribution',ci(post))
