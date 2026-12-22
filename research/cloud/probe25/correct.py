import json,random,re,hashlib,ast,operator
from fractions import Fraction
from pathlib import Path
rng=random.Random(2501);rows=[];seen=set()
def calc(e):
 def ev(n):
  if isinstance(n,ast.Constant) and type(n.value)==int:return Fraction(n.value)
  return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(n.op)](ev(n.left),ev(n.right))
 return ev(ast.parse(e,mode='eval').body)
for f in range(20):
 i=0
 while i<30:
  x,y=rng.sample(range(16,46),2);a,b,c,d=rng.sample(range(3,10),4);h=rng.randint(11,19);t=x*a;u=x+y;w=x+h
  A,B,C=rng.sample('Amy Kai Maria Lee Zak Joy Ray Beth Tom Lucy Karl Bob Jane Eve'.split(),3)
  story,ask,role,e,tail,g=[
  (f'{A} has {t} coins, which is {a} times as many as {B} has. {C} has {b} fewer coins than twice the number {B} has.', 'How many coins do all three have together?',f'the number of coins {B} has',f'{t} / {a}',f'{t}+M+2*M-{b}',t+3*x-b),
  (f'A bakery uses {a} cups of flour per batch. It used {t} cups yesterday. Today it made {b} more batches than yesterday. Each batch yields {h} rolls.',f'How many rolls did it make over both days?', 'the number of batches yesterday',f'{t} / {a}',f'(M+M+{b})*{h}',(2*x+b)*h),
  (f'{A} paid {t} dollars for {a} identical chairs. Another shop charges {b} dollars less per chair but adds a single delivery fee of {h} dollars.',f'How many dollars would {c} chairs delivered from the other shop cost?', 'the original price per chair',f'{t} / {a}',f'(M-{b})*{c}+{h}',x*c-b*c+h),
  (f'A tank had {t} liters when it was full. It lost one part out of every {a} equal parts of its original contents. Then twice the amount lost was added.',f'After {h} liters were drawn off, how many liters remained?', 'the volume lost in liters',f'{t} / {a}',f'{t}-M+2*M-{h}',t+x-h),
  (f'After giving away {h} cards, {A} had {x} left. {B} started with {b} times as many as {A} started with and gave away {y}.', 'How many cards do they have left combined?',f'the number of cards {A} started with',f'{x} + {h}',f'{x}+M*{b}-{y}',x+b*w-y),
  (f'{A} is {x} years old. {B} is {h} years older. {C} is twice as old as {B} is now.',f'What will the sum of their ages be in {a} years?',f'the current age of {B}',f'{x} + {h}',f'{x}+M+2*M+3*{a}',x+3*w+3*a),
  (f'A theater sold {x} adult tickets and {y} child tickets. Every ticket included a {a} dollar fee. In addition, each adult paid {h} dollars and each child paid {b} dollars.', 'How many dollars did the theater collect including fees?', 'the total number of tickets',f'{x} + {y}',f'M*{a}+{x}*{h}+{y}*{b}',x*(a+h)+y*(a+b)),
  (f'A bus left with {x} adults and {y} children. At each of {a} stops, {b} people boarded and {c} got off.', 'How many people were on the bus after the last stop, excluding the driver who was not counted?', 'the initial passenger count',f'{x} + {y}',f'M+{a}*({b}-{c})',u+a*b-a*c),
  (f'A club has {u} members. Of those, {y} are juniors and the others seniors. Seniors pay {h} dollars each per month and juniors pay {b} each.',f'How many dollars in dues are collected over {a} months?', 'the number of seniors',f'{u} - {y}',f'(M*{h}+{y}*{b})*{a}',a*x*h+a*y*b),
  (f'A shop had {u} mugs before selling some at {h} dollars each. It had {y} left after the sale. Each mug it sold cost the shop {a} dollars to acquire.',f'What was the profit in dollars on the sold mugs after a total booth fee of {b} dollars?', 'the number of mugs sold',f'{u} - {y}',f'M*({h}-{a})-{b}',x*h-x*a-b),
  (f'A runner plans to run {u} miles over two weeks. After the first week, {y} miles remain. A sponsor pays {a} dollars per mile in week one and twice that rate in week two.', 'How many dollars will the runner earn in total upon finishing?', 'the miles run in week one',f'{u} - {y}',f'M*{a}+{y}*2*{a}',a*(u+y)),
  (f'A concert hall seats {u} people. There were {y} empty seats. Of those attending, {b} got in free. Each other attendee paid {h} dollars.',f'If the hall charges a flat rental of {x+7} dollars, how many dollars of ticket revenue remain after rental?', 'the number of people attending',f'{u} - {y}',f'(M-{b})*{h}-{x+7}',h*x-b*h-x-7),
  (f'A printer makes {x} flyers per minute. It ran for {a} minutes in the morning. In the afternoon it made {h} fewer flyers than in the morning.',f'If {b} flyers from each session were discarded, how many usable flyers remained in total?', 'the morning production before discards',f'{x} * {a}',f'M+M-{h}-2*{b}',2*t-h-2*b),
  (f'A farm has {a} pens of {x} hens each. There are {h} fewer ducks than hens. Each bird eats {b} ounces per day.', 'How many ounces of feed do all the birds need per day?', 'the total number of hens',f'{a} * {x}',f'(M+M-{h})*{b}',2*b*t-h*b),
  (f'{A} works {a} hours each weekday at {x} dollars per hour. On Saturday the total pay is twice one weekday pay. Sunday is unpaid.',f'After paying {h} dollars for transport on each day worked, how many dollars does {A} keep in a week?', 'the gross pay for one weekday',f'{a} * {x}',f'5*M+2*M-6*{h}',7*t-6*h),
  (f'A store ordered {a} cartons of {x} lamps each. It sold all but {h} lamps for {b} dollars apiece and sold the rest at a discount of one dollar per lamp.', 'What were total sales in dollars?', 'the number of lamps ordered',f'{a} * {x}',f'(M-{h})*{b}+{h}*({b}-1)',t*b-h),
  (f'A rectangle has perimeter {2*u} meters and length {max(x,y)} meters.',f'How many square meters of its area are left after removing a square with side {b} meters from a corner?', 'the width of the rectangle',f'{2*u} / 2 - {max(x,y)}',f'M*{max(x,y)}-{b}*{b}',x*y-b*b),
  (f'{A} and {B} together saved {2*x+h} dollars. {A} saved {h} dollars more than {B}.',f'If {B} spends {a} dollars and then triples the remaining money, how many dollars does {B} have?',f'the amount {B} saved',f'({2*x+h} - {h}) / 2',f'(M-{a})*3',3*x-3*a),
  (f'A box contained red and white tiles in the ratio {a} to {b}, with {(a+b)*x} tiles altogether.',f'If {h} red tiles were replaced with white ones, how many more white tiles than red tiles are there now?', 'the original number of red tiles',f'{(a+b)*x} / ({a} + {b}) * {a}',f'{(a+b)*x}-2*(M-{h})',(b-a)*x+2*h),
  (f'A cyclist rode for {a} hours at {x} miles per hour without breaks, then rested for one hour, then rode for {b} hours at {y} miles per hour.',f'How many miles short of a {t+b*y+h} mile goal was the cyclist after both rides?', 'the distance traveled during both rides',f'{a} * {x} + {b} * {y}',f'{t+b*y+h}-M',h)
  ][f]
  m=calc(e);assert m.denominator==1 and calc(tail.replace('M',f'({e})'))==g
  m=int(m);q=story+' '+ask;nums=set(map(int,re.findall(r'\d+',q)))
  if q in seen or min(g,m)<10 or m==g or {m,g}&nums or (f==18 and a>b) or (f==19 and g in (b*y,t)):continue
  seen.add(q);p=f*30+i;i+=1
  cues={'none':'','neutral':'Find a useful intermediate quantity.','role':'Find '+role+'.','expr':f'A useful calculation is {e}.','result':f'A useful intermediate value is {m}.','both':f'A useful calculation is {e} = {m}.','named':f'The value of {role} is {m}.'}
  versions={k:q+(' Hint: '+s if s else '') for k,s in cues.items()}
  versions.update(sub=story+' What is '+role+'?',math='What is the value of '+tail.replace('M',f'({e})')+'?')
  for k,v in versions.items():
   gold=m if k=='sub' else g
   assert gold not in set(map(int,re.findall(r'\d+',v)))
   rows.append(dict(id=f'{p}-{k}',family=f,p=p,kind=k,mid=m,question=v,gold=str(gold)))
assert len(rows)==5400 and len(seen)==600
rng.shuffle(rows);data=json.dumps(rows,indent=1).encode();Path('corrected.json').write_bytes(data);print(len(rows),hashlib.sha256(data).hexdigest())
