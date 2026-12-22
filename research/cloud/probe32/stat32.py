from check32 import *
V=json.load(open('bits'+sys.argv[1]+'.json'));A=list(V)
def mat(k):return np.array([[V[a][i+'_'+k] for i in I] for a in A])
def ci(v):
 if len(v)==0:return []
 r=random.Random(3201);b=sorted(sum(r.choices(v.tolist(),k=len(v)))/len(v) for _ in range(10000));return np.round([100*v.mean(),b[249]*100,b[9749]*100],2)
for k in K:
 x=mat(k);print(k,x.sum(1),ci(x[0]-x[1]))
for u,v in [('named','num'),('role','control'),('named','raw'),('given','join')]:
 x=mat(u)-mat(v);w=x[1]-x[0];print(u,v,x.sum(1),ci(w),'gains',(x>0).sum(1),'losses',(x<0).sum(1))
 if u=='named' and v=='num':print('drop',[(f,sum(w[j] for j,i in enumerate(I) if M[i][0]!=f)) for f in sorted(set(z[0] for z in M.values()))])
for ks in ['sub','sub tail','sub math','one two','one two math','one two step tail']:
 mask=np.logical_and.reduce([mat(k)[:2].all(0) for k in ks.split()]);print(ks,mask.sum(),*[mat(k)[:,mask].sum(1) for k in ['raw','repeat','join','given']]);
for k in ['raw','join']:
 y=mat(k);b=mat('one')*mat('two');print(k,'parts pass yet fail',(b*(1-y)).sum(1),'pass both',b.sum(1),'ratio among new errors',[(int(((y[j]-y[1-j])==1).sum()),int((((y[j]-y[1-j])==1)*b[1-j]).sum())) for j in [0,1]])
print('repeat flips',(mat('raw')!=mat('repeat')).sum(1))
