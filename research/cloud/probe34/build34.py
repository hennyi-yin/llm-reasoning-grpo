import json,random,re
r=random.Random(3401);Q=[]
phrases='did Kate buy of @|are there in the form of @|did Michael earn from @|did the bookstore earn from @|did @ earn|did @ bring|did Tim sleep during @|did the orchard produce as @|are there in @|did Matt score from @|did @ spend|does Reina have in the form of @|did Shaniqua earn from @|does @ have|did @ drive|does Steve need for @|did @ use|did @ pay|did Hank spend on @|did @ play|did @ achieve|are there at @|did @ pay|did the leaf travel in @'.split('|')
for f,line in enumerate(open('sources.txt')):
 src,nums,L,R,A,B,u,verb=line.strip().split('|');seen=set()
 for j in range(6):
  while True:
   a,b,c,d=map(int,nums.split()) if j==0 else r.sample(range(3,16),4)
   if j and src=='1068':b,d=2,3
   if j and src=='828':b,d=r.sample(range(5,11),2)
   if j and src=='2397':b,d=r.sample(range(2,7),2)
   if j and src=='2706':c=a
   x,y=a*b,c*d;g=[x,y,x+y,abs(x-y),max(x,y)]
   if len(set(g))==4 and x!=y and (x,y) not in seen and (not j or not set(g)&{a,b,c,d}):break
   assert j,src
  seen.add((x,y));F=[z.replace('@',str(m)).replace('#',str(n)) for z,m,n in [(L,a,b),(R,c,d)]]
  names=[A.replace('X',str(b)),B.replace('Y',str(d))]
  asks=[f'How many {u} '+phrases[f].replace('@',v)+'?' for v in names]
  if f in (0,1,7,11):asks=['How many '+['@ did Kate buy?','@ are there?','','','','','','kilograms of @ did the orchard produce?','','','','@ does Reina have?'][f].replace('@',n) for n in names]
  asks+=[f'How many {u} {verb} in total?',f'What is the absolute difference in {u} between {names[0]} and {names[1]}?',f'Of the two quantities for {names[0]} and {names[1]}, what is the larger number of {u}?']
  for o in [0,1]:
   for h,q in enumerate(asks):Q.append(dict(id=f'{f:02}{j}{o}{h}',question=' '.join([F[o],F[1-o],q]),gold=str(g[h])))
assert len(set(x['question'] for x in Q))==len(Q)==1440
r.shuffle(Q);json.dump(Q,open('cases.json','w'))
