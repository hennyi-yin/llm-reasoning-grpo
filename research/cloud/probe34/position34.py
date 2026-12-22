from common import *
V=json.load(open('scores4.json'));I=sorted(V['direct']);G={x['id']:int(x['gold']) for x in Q}
for a in V:
 T=np.load(a+'.proof.npy');U=np.stack([T[:,:,0,0],T[:,:,1,1]],2);W=np.stack([T[:,:,1,0],T[:,:,0,1]],2)
 print(a, 'recovery harm stable',*((U[...,0]*2+W[...,0]==k).sum() for k in [1,2,3,0]),'strict merges repaired', (U[...,3]*W[...,0]).sum(),(W[...,3]*U[...,0]).sum(),'single same both', (T[:,:,:,0,0]*T[:,:,:,1,0]).sum())
 print('original',*np.loadtxt(a+'.tab',int)[::6].sum(0))
for a,b in [('old','direct'),('archive_sft','base'),('old','archive_sft')]:
 X=np.loadtxt(a+'.tab',int).reshape(24,6,-1)-np.loadtxt(b+'.tab',int).reshape(24,6,-1);B=np.random.default_rng(3401).integers(24,size=(10000,24));z=(X[...,3]-X[...,2]).sum(1);print(a,b,z.sum(),np.quantile(z[B].sum(1),[.025,.975]),z.min(),z.max())
