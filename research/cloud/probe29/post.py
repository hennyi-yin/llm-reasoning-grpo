from stats import *
from collections import Counter
from decimal import Decimal
T={a:tab(d) for a,d in V.items()};blind=[];cases=[]
for a,x in T.items():
 d,_=read(a);w=V[a];Z=[]
 for j,(i,f,g,n,u,scope,v,ask,q) in enumerate(L):
  score=x['raw'][j];s=d[i+'-raw']['text'];vls=re.findall(r'(?<![\d.])\d+(?:\.\d+)?',s.split('\\boxed')[0].replace(',',''));match=n in vls;novel=n not in re.findall(r'\d+',q.replace(',',''));Z.append([novel,match,match*novel,match*novel*score,match*novel*(1-score)])
  if not score and a in A[:2]:blind.append([a,i,q,g,n,scope,s])
  if a in A[:2] and x['scope'][j]!=x['pad'][j]:cases.append([a,i,q,g,n,scope,d[i+'-pad']['text'],d[i+'-scope']['text']])
 for k,l in [('scope','pad'),('scope','raw'),('subscope','subpad'),('full','null')]:print(a,k,l,'win/loss',sum(x[k]>x[l]),sum(x[k]<x[l]))
 print('hits',a,np.sum(Z,axis=0),'raw miss clip len',np.round(np.mean([w[i+'-raw'][2:5] for i,*_ in L],0),3))
 for k in ['raw','pad','scope','subpad','subscope']:
  print(a,k,'n-as-answer',sum(w[i+'-'+k][5]!='NA' and Decimal(w[i+'-'+k][5])==Decimal(n) for i,f,g,n,*_ in L))
 x['repeatable']=x['raw']*x['repeat'];x['joint']=x['raw']*x['subraw'];x['jointS']=x['scope']*x['subscope'];x['jointP']=x['pad']*x['subpad']
for b in [blind,cases]:random.Random(2901).shuffle(b)
json.dump([blind,cases],open('blind.json','w'));print('blind',len(blind),len(cases))
d,s=T['direct'],T['old'];g={k:d[k]-s[k] for k in d}
for k in ['repeatable','joint','jointS','jointP']:print(k,sum(d[k]),sum(s[k]),ci(g[k]))
print('joint effect',ci(g['jointP']-g['jointS']));print('interaction',ci(g['many']-g['one']-g['same']+g['same1']))
for f in fam:
 h=np.array([l[1]==f for l in L]);print(f,h.sum(),*[z[k][h].sum() for k in ['raw','pad','scope','subpad','subscope'] for z in [d,s]])