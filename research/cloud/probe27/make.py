import json,random,hashlib,re
from pathlib import Path
rng=random.Random(2701);rows=[];seen=set()
cue={'raw':'','care':'Read the information carefully before solving the problem.\n','goal':'Before calculating, state briefly which quantity the question asks for.\n','plan':'Before calculating, state briefly how you will solve the problem.\n'}
for f in range(16):
 for j in range(24):
  p=f*24+j
  while True:
   x,y=rng.sample(range(15,42),2);k,h,b0,b1,c0,c1=rng.sample(range(3,11),6);t=x*k;u=x+y
   def template(b,c):
    return [
     (f'A store sold {x} novels on Monday and {y} novels on Tuesday.',f'The store received {b} dollars per novel.',f'The publisher had charged the store {c} dollars per novel.', 'How many dollars did customers pay in total for those novels?', 'How many dollars did the store pay the publisher in total for those novels?',u*b,u*c),
     (f'A farm has {k} barns with {x} cows per barn.',f'Each cow eats {b} pounds of hay daily.',f'Each cow drinks {c} gallons of water daily.', 'How many pounds of hay do the cows eat in a day?', 'How many gallons of water do the cows drink in a day?',t*b,t*c),
     (f'A printer made {u} posters and discarded {y} defective ones.',f'Each good poster needs {b} clips.',f'Each good poster sells for {c} dollars.', 'How many clips are needed for all the good posters?', 'How many dollars will all the good posters sell for?',x*b,x*c),
     (f'A baker evenly divides {t} ounces of dough into {k} batches.',f'A small loaf weighs {b} ounces less than one batch.',f'A large loaf weighs {c} ounces more than one batch.', 'How many ounces do two small loaves weigh together?', 'How many ounces do two large loaves weigh together?',2*(x-b),2*(x+c)),
     (f'The center shelf holds {x} history books and {y} science books and nothing else.',f'The top shelf holds {b} fewer books than the center shelf.',f'The bottom shelf holds {c} more books than the center shelf.', 'How many books are on the top and center shelves combined?', 'How many books are on the bottom and center shelves combined?',2*u-b,2*u+c),
     (f'A pool had {u} swimmers, then {y} left and no one else entered or left.',f'Each remaining swimmer swam {b} laps before lunch.',f'Each remaining swimmer swam {c} laps after lunch.', 'How many laps did the remaining swimmers swim in total before lunch?', 'How many laps did the remaining swimmers swim in total after lunch?',x*b,x*c),
     (f'A taxi company recorded {t} miles across {k} equally long trips.',f'The fee for one trip is {b} dollars per mile plus a flat {h} dollars.',f'Fuel costs {c} dollars per mile.', 'What is the fee in dollars for one trip?', 'What is the fuel cost in dollars for one trip?',x*b+h,x*c),
     (f'A theater sold {x} tickets online and {y} at the door.',f'Each ticket earned the theater {b} dollars in admission revenue.',f'Each ticket earned a separate charity {c} dollars in donations.', 'How many dollars in admission revenue did the theater earn?', 'How many dollars in donations did the charity earn?',u*b,u*c),
     (f'A trip has {k} legs of {x} miles each.',f'The east detour would add {b} miles to each leg.',f'The west shortcut would save {c} miles on each leg.', 'How many miles would the entire trip cover using only the east detour?', 'How many miles would the entire trip cover using only the west shortcut?',t+k*b,t-k*c),
     (f'Last week a shop made {x} cakes on Saturday and {y} on Sunday.',f'This Saturday it made {b} more cakes than last weekend combined.',f'This Sunday it made {c} fewer cakes than last weekend combined.', 'How many cakes were made across the two Saturdays?', 'How many cakes were made across the two Sundays?',x+u+b,y+u-c),
     (f'A pack of {k} identical books costs {t} dollars.',f'A pen costs {b} dollars less than one book.',f'A notebook costs {c} dollars less than one book.', 'What is the total cost of a pen and one book in dollars?', 'What is the total cost of a notebook and one book in dollars?',2*x-b,2*x-c),
     (f'A gym has {u} members including {y} children, and everyone else is an adult.',f'Each adult uses {b} towels per week.',f'Each adult visits the gym {c} times per week.', 'How many towels do the adults use in two weeks?', 'How many visits do the adults make in two weeks?',2*x*b,2*x*c),
     (f'A mill produced {t} sacks over {k} days at a constant daily rate.',f'A second mill produced {b} more sacks per day than the first.',f'A third mill produced {c} more sacks per day than the first.', 'How many sacks did the second mill produce in that period?', 'How many sacks did the third mill produce in that period?',t+b*k,t+c*k),
     (f'A factory has {k} teams of {x} workers each.',f'Each worker packed {b} boxes yesterday.',f'Each worker packed {c} boxes today.', 'How many boxes did the factory pack yesterday?', 'How many boxes did the factory pack today?',t*b,t*c),
     (f'A school invited {u} pupils to a trip and {y} declined, and all others went.',f'The school paid {b} dollars per attending pupil for travel.',f'The school paid {c} dollars per attending pupil for food.', 'How much did the school pay in dollars just for travel?', 'How much did the school pay in dollars just for food?',x*b,x*c),
     (f'A red ribbon measures {x} centimeters and a white one measures {y} centimeters.',f'The green ribbon is {b} centimeters longer than the red and white ribbons combined.',f'The blue ribbon is {c} centimeters longer than the red and white ribbons combined.', 'What is the combined length in centimeters of the red, white and green ribbons?', 'What is the combined length in centimeters of the red, white and blue ribbons?',2*u+b,2*u+c)
    ][f]
   def item(i,l,g,short=False):
    b=[b0,b1][i];c=[c0,c1][l];v=template(b,c);parts=[v[g+1]] if short else ([v[1],v[2]] if j%2==0 else [v[2],v[1]])
    return ' '.join([v[0],*parts,v[3+g]]),v[5+g]
   group=[item(i,l,g) for g in range(2) for i in range(2) for l in range(2)];qs={q for q,a in group}
   if len(qs)==8 and not qs&seen and len({a for q,a in group})==4 and all(a not in map(int,re.findall(r'\d+',q)) for q,a in group):break
  seen.update(qs)
  for g in range(2):
   for z in ['00','01','10','11','short','goal','plan']:
    q,a=item(*map(int,z if z.isdigit() else '00'),g,z=='short');q=cue.get(z,'')+q
    rows.append(dict(id=f'{p}-{g}-{z}',family=f,p=p,g=g,kind=z,question=q,gold=str(a)))
for r in json.load(open('../mechanism24/dev22.json')):
 for k,s in cue.items():rows.append(dict(id=r['id']+'-'+k,source=r['id'],kind=k,question=s+r['question'],gold=str(r['gold'])))
assert len(rows)==len({r['id'] for r in rows})==7376
rng.shuffle(rows);b=json.dumps(rows).encode();Path('cases.json').write_bytes(b);print(len(rows),len(seen),hashlib.sha256(b).hexdigest())
