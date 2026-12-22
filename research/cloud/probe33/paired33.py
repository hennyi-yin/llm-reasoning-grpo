from extra33 import *
D,O,S,B=[np.loadtxt(a+'.proof',dtype=int).reshape(90,8,10) for a in A]
print('overlap', (O[:,:,5]*S[:,:,5]).sum(),(O[:,:,2]*S[:,:,2]).sum(),sum(ok('old',i)==ok('archive_sft',i) for i in I),sum(val('old',i)==val('archive_sft',i) for i in I))
b=np.random.default_rng(3301).integers(90,size=(10000,90))
def report(x):
 t=x.sum(1);print(t.sum(),np.quantile(t[b].sum(1),[.025,.975]),[t[f::5].sum() for f in range(5)])
for j in (5,2):
 x=O[:,:,j]-D[:,:,j];report(x);report(x*(1-2*D[:,:,1]))
print('strict first and second',[(a,(a1[:,:,5]*(1-D[:,:,1])).sum(),(a1[:,:,5]*D[:,:,1]).sum()) for a,a1 in zip(A,[D,O,S,B])]);print('independent gap by role position')
for j in (0,1):report((O[:,:,2]-D[:,:,2])*(D[:,:,1]==j))
print('excess flip',sum(O[:,:,6].flatten()),sum(D[:,:,6].flatten()))
