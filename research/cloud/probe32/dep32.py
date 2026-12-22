from check32 import *
V=json.load(open('scores4.json'));B=json.load(open('bits3.json'));J=[i for i in I if all(V[a][i+'_'+k][0] for a in A[:2] for k in ['step','tail'])];print(len(J))
for a in A:
 d,h=read(a);X=[i for i in J if not V[a][i+'_math'][0]]
 print(a,'errors',X,'raw right',[i for i in X if V[a][i+'_raw'][0]])
 for t in [True,False]:
  L=[i for i in J if ('/' in D[i+'_math']['question'])==t];print(t,len(L),sum(i in X for i in L),sum(d[i+'_math']['text'].startswith('First divide') for i in L))
 if a=='old':
  for i in X:print(i,D[i+'_math']['question'],*[V[b][i+'_math'][-1] for b in A],int(d[i+'_math']['text']==read('archive_sft')[0][i+'_math']['text']))
