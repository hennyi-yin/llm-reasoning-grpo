from wronggoal import *
U={}
for a in V:
 U[a]=np.array([[[V[a][f'{i}-{e}-{g}-raw'][0] for g in [0,1]] for e in [0,1]] for i in ix]);print(a,U[a].sum((0,1)))
z=U['direct']-U['old'];di=z[:,:,1]-z[:,:,0];print('diff',di.mean(),np.quantile(di.mean(1)[idx].mean(1),[.025,.975]));h=U['direct'][:,:,0]*U['old'][:,:,0];print('both original correct',h.sum(),*[np.sum(h*U[a][:,:,1]) for a in V]);print('all original correct',h.prod(1).sum(),*[np.sum(h.prod(1)*U[a][:,:,1].prod(1)) for a in V]);print('original values',h[:,0].sum(),*[np.sum(h[:,0]*U[a][:,0,1]) for a in V])
