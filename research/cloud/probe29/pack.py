from stats import *
import zlib,base64,hashlib,itertools
F=[]
for a,d in V.items():
 x=tab(d);Y=[]
 for j in range(120):Y.append([d[f'p{j}-{k}{z}'][0] for k in range(4) for z in (0,1)])
 F.append(np.array(Y));print(a,'probe',np.sum(Y,0),'raw repeat changed',sum(x['raw']!=x['repeat']),'raw vs repeat',ci(x['raw']-x['repeat']))
for b,a in [(0,1),(2,3)]:
 if len(F)<=a:break
 g=F[b]-F[a];did=g[:,[0,2,4]].mean(1)-g[:,[1,3,5]].mean(1);c=did.reshape(20,6).mean(0);idx=np.random.default_rng(2901).integers(6,size=(10000,6));print('no vs yes',ci(did),'template',np.round(c*100,2),np.round(100*np.quantile(c[idx].mean(1),[.025,.975]),2));print('leave1',np.round(100*(sum(c)-c)/5,2))
 if b==0:
  h=(F[1][:,[0,2,4]]==0)&(F[0][:,[0,2,4]]==1);print('both convert yes',np.sum(h*(F[0][:,[1,3,5]]*F[1][:,[1,3,5]])),h.sum())
for group,keys in [('real',[l[0]+'-'+k for l in L for k in K]),('synthetic',[f'p{j}-{k}{z}' for j in range(120) for k in range(4) for z in (0,1)]),('ref',['r'+str(j)+'-raw' for j in R])]:
 raw=np.packbits([d[key][0] for d in V.values() for key in keys]).tobytes();z=base64.b64encode(zlib.compress(raw,9)).decode();print(group,hashlib.sha256(raw).hexdigest(),z)
