from adherence import *
M=json.load(open('out'+sys.argv[1]+'.json'));J={}
def operands(s):
 s=re.sub(r'\\times|\\cdot|\\div|[×÷xX]','*',s.replace(',',''))
 return {int(n) for e in re.findall(r'(?<![\d.])\d+(?:\s*[-+*/]\s*\d+)+(?!\d|\.\d)',s) for n in re.findall(r'\d+',e)}
for a,V in M.items():
 Y=[];d=outputs(a)
 for p in range(384):
  for g in range(2):
   for k in ['00','01','10','11']:
    s=f'{p}-{g}-';i=s+k;l=(k[0]+str(1-int(k[1]))) if g==0 else str(1-int(k[0]))+k[1]
    q,r=[D[s+j]['question'] for j in (k,l)];ns,ms=[list(map(int,re.findall(r'\d+',x))) for x in (q,r)];z=[(x,y) for x,y in zip(ns,ms) if x!=y];assert len(z)==1
    x,y=z[0];u,v=ns[:2];ok=min(x,y)>2 and ns.count(x)==ms.count(y)==1 and not {x,y}&{u+v,u*v,u-v,u//v,int(D[i]['gold'])}
    ops=operands(d[i]);b=int(x in ops);c=int(y in ops);w=1-V[i][0];Y.append([ok,ok*w,ok*b,ok*c,ok*(b-c),ok*w*(b-c),ok*w*(1-b+c),ok*bool(ops),ok*w*b,ok*w*c])
 t=J[a]=np.array(Y,dtype=int).reshape(16,-1,10);print(a,t.sum((0,1)))
for m,h in [('old','direct'),('archive_sft','base')]:
 if m not in J:continue
 t=J[m]-J[h];idx=np.random.default_rng(2701).integers(16,size=(10000,16));W=t.sum(1)[idx].sum(1)/J[m].sum(1)[idx].sum(1)[:,0:1];print(m,np.round(np.quantile(W,[.025,.975],axis=0)*100,2))
