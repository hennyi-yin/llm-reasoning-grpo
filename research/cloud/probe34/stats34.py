from common import *
V=json.load(open('scores'+sys.argv[1]+'.json'));I=sorted(V['direct']);G={x['id']:int(x['gold']) for x in Q};T={}
def arr(L):return np.array(L).reshape(24,6,2,5)
g=arr([G[i] for i in I]);x,y=g[...,0],g[...,1];assert np.all(x+y==g[...,2]) and np.all(abs(x-y)==g[...,3]) and np.all(g[:,:,0]==g[:,:,1])
for a,w in V.items():
 C=arr([int(w[i][0]) for i in I]);P=arr([float(w[i][5]) if w[i][5]!='NA' else np.nan for i in I]);assert not ((P==g)&(C==0)).any()
 first=C[:,:,0,0]+C[:,:,1,1];last=C[:,:,0,1]+C[:,:,1,0];pair=C[:,:,:,2:4].sum((2,3));single=first+last
 plus=(P==g[...,2:3]);diff=(abs(P)==g[...,3:4]);merge=plus|diff
 assert not (merge[...,:2]*C[...,:2]).any()
 T[a]=np.stack([single,pair,first,last,merge[...,:2].sum((2,3)),plus[...,:2].sum((2,3)),C[...,4].sum(2),merge[...,4].sum(2),C[...,2].sum(2),C[...,3].sum(2),C.prod(3).sum(2),C[...,2:4].prod(3).sum(2),(merge[...,:2]*C[...,2:4].prod(3,keepdims=True)).sum((2,3)),(P[...,2]==P[...,3]).sum(2)],axis=-1)
 print(a,*T[a].sum((0,1)), 'miss',sum(z[2] for z in w.values()),'clip',sum(z[3] for z in w.values()))
 np.savetxt(a+'.tab',T[a].reshape(144,-1),fmt='%d')
B=np.random.default_rng(3401).integers(24,size=(10000,24));D=T['direct']-T['old'];u,v,f,l,m=[D[...,j] for j in range(5)]
for k,z in zip(['select','combine','interaction','position','merge','2M-gap','sum','diff','max','bothokmerge'],[u,v,u-v,f-l,-m,-2*m-u,D[...,8],D[...,9],D[...,6],-D[...,12]]):
 r=z.sum(1);print(k,z.sum(),np.quantile(r[B].sum(1),[.025,.975]),z[:,0].sum(),z[:,1:].sum(),sum(r>0),sum(r<0))
