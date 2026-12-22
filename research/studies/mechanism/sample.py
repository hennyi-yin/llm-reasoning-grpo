from trace23 import *
import random
rng=random.Random(310)
pick=[]
for a,b in [('d','g'),('g','d')]:
 pick+= [(k,a) for k in rng.sample(sorted(k for k,v in D.items() if k.startswith('test') and k!='test-28' and v[a][0]==0 and v[b][0]==1),20)]
rng.shuffle(pick)
json.dump(pick,open('holdkeys.json','w'))
with open('cards.txt','w') as f:
 for i,(k,a) in enumerate(pick):
  print(i,D[k]['q'],D[k][a][1].split('\\boxed')[0],file=f,sep='\n')
  print('###',file=f)
for x in open('cards.txt').read().split('###')[:10]:print(x.strip()[:680])
