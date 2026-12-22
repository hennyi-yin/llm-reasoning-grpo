from stats import *
from decimal import Decimal
M=json.load(open('out'+sys.argv[1]+'.json'));L={}
for a,V in M.items():
 H,T=measure(V);Y=[]
 for p in range(384):
  t=[]
  for g in [0,1]:
   vals=[]
   for k in ['00','01','10','11']:
    i=f'{p}-{g}-{k}';v=V[i];r=v[5];q=D[i];u=Decimal(q['gold']);o=Decimal(D[f'{p}-{1-g}-{k}']['gold']);wrong=not v[0];pair=k[0]+str(1-int(k[1])) if g==0 else str(1-int(k[0]))+k[1];v2=V[f'{p}-{g}-{pair}'];r2=v2[5]
    e=Decimal(r) if r!='NA' else None;category=0 if not wrong else 1 if e==o else 2 if e in (o+u,abs(o-u)) else 3 if e is not None and r2!='NA' and r!=r2 else 4
    vals.append([int(category==c) for c in range(5)]+[v[0]*v2[0],int(wrong and e!=None and r2!='NA' and r!=r2),int(v[0] and not v2[0])])
   t.append(vals)
  Y.append(t)
 L[a]=np.array(Y);print(a,'success other sum/diff varying remaining invboth wrongchanged invlost',L[a].sum((0,1,2)))
 print('syn short rescue harm',sum((H['short']-H['00']).ravel()>0),sum((H['short']-H['00']).ravel()<0))
 for k,l in [('goal','raw'),('goal','plan'),('care','raw')]:print('dev',k,l,sum(T[k]>T[l]),sum(T[k]<T[l]))
for u,v in [('direct','old'),('base','archive_sft')]:
 if u not in M:continue
 (d,a),(s,b)=measure(M[u]),measure(M[v]);print('EXTRA',u,v)
 for k in ['short','00','goal','plan']:
  z=d[k]-s[k];print(k,int(d[k].sum()),int(s[k].sum()),ci(z))
 joint=d['short']*s['short'];print('both short correct',joint.sum(),(joint*d['00']).sum(),(joint*s['00']).sum(),ci(joint*(d['00']-s['00'])))
 for z in (L[u]-L[v]).transpose(3,0,1,2):print('category',ci(z))
 x=(d['00']-s['00']-d['short']+s['short']).reshape(16,48).sum(1);print('byfamily',x.tolist(),'loo',[(x.sum()-f)/7.2 for f in [max(x),min(x)]])
 for k in K:print('dev',k,sum(a[k]),sum(b[k]),ci(a[k]-b[k]))
 if u=='direct':
  for f in range(16):print(f,*[z[k][f*24:f*24+24].sum() for k in ['00','short','goal','plan'] for z in [d,s]])
