import random,json,re,itertools
r=random.Random(3301);Q=[]
for i in range(180):
 f=i%10
 names=['Ava Mia','Ben Tom','Eva Zoe','Sam Max','Lucy Lily','Jack John'][i//10%6].split()
 while True:
  x,y=sorted(r.sample(range(6,24),2));a,b=r.sample(range(3,11),2);k=r.randint(11,28)
  if i//10%2:x,y=y,x
  def make(n,x,y,a,b):
   return [
   (f'{n} has {x*5} beads of which {a} are red.','',f'How many non-red beads does {n} have?',5*x-a),
   (f'{n} packs {x} boxes with {a} cups in each.','',f'How many cups does {n} pack?',x*a),
   (f'{n} runs {x*a} miles in {a} hours.','',f'What is the average speed of {n} in miles per hour?',x),
   (f'{n} buys {x} books at {a} dollars each and pays with {x*a+k+a} dollars.','',f'How many dollars in change does {n} get?',k+a),
   (f'{n} bakes {x} trays of {a} cookies each and gives away {k} cookies.','',f'How many cookies does {n} have left from that batch?',x*a-k),
   (f'{n} worked {x} hours.',f'The two workers split {k*(x+y)} dollars in proportion to hours worked.',f'How many dollars does {n} receive?',k*x),
   (f'{n} sold {x} tickets.',f'Each seller earns {k} dollars per ticket they sell plus 2 dollars per ticket sold by the other seller.',f'How many dollars does {n} earn?',k*x+2*y),
   (f'{n} starts with {4*x} cards.','Each gives the other a quarter of their own starting cards simultaneously.',f'How many cards does {n} end up with?',3*x+y),
   (f'{n} scored {x} goals.','Each player gains 5 points per goal they score and loses 1 point per goal their opponent scores. Both start at zero points.',f'What is the final point total for {n}?',5*x-y),
   (f'{n} brought {x} apples.',f'Each person also brought twice as many pears as the other person brought apples. These were the only fruits.',f'How many pieces of fruit did {n} bring?',x+2*y)][f]
  def facts(l):return make(names[l],x,y,a,b),make(names[1-l],y,x,b,a)
  U,V=facts(0);g=[U[3],V[3]]
  if min(g)>2 and g[0]!=g[1] and not set(g)&set(map(int,re.findall(r'\d+',U[0]+V[0]+U[1]))) and all(U[0].split(' ',1)[1] not in e['question'] or V[0].split(' ',1)[1] not in e['question'] for e in Q):break
 for l,o,h in itertools.product(range(2),repeat=3):
  F=facts(l);q=' '.join(filter(None,[F[o][0],F[1-o][0],F[0][1],F[h][2]]))
  Q.append(dict(id=f'{i:03}{l}{o}{h}',question=q,gold=str(g[h])))
assert len(set(e['question'] for e in Q))==1440
r.shuffle(Q);json.dump(Q,open('cases.json','w'))
