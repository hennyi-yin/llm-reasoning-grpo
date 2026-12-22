import random,json,hashlib
from pathlib import Path
rng=random.Random(2401);rows=[]
names='Eva Max Helen John Rita Dan Rose Jack Lilly Frank Olivia Henry Amy Tim Nora Leo Ella Bob Daisy Carl'.split()
for f in range(6):
 for i in range(40):
  A,B=rng.sample(names,2); x,y=rng.sample(range(13,40),2);k=rng.randint(3,8);h=rng.randint(2,9);t=[A,B][i%2];p=40*f+i
  for swap in range(2):
   a,b=[(x,y),(y,x)][swap];v=[a,b][i%2]
   def make(n,z):
    return [f'{n} bought {z} bags of apples.',f'{n} earns {z} dollars per hour.',f'{n} has {z} boxes of pens.',f'{n} originally had {z} marbles.',f'{n} owns {z} red beads.',f'{n} runs {z} miles per week.'][f]
   tail,expr,g=[(f'Each bag holds {k} apples. How many apples did {t} buy?',f'{v} * {k}',v*k),(f'{t} worked for {k} hours and received an extra bonus of {h} dollars. How many dollars did {t} earn including the bonus?',f'{v} * {k} + {h}',v*k+h),(f'Each box contains {k} pens. If {t} gives away {h} pens, how many pens does {t} have left?',f'{v} * {k} - {h}',v*k-h),(f'{t} gave away {k} marbles and then doubled the number remaining. How many marbles does {t} have now?',f'({v} - {k}) * 2',(v-k)*2),(f'{t} has {k} more blue beads than red beads. How many red and blue beads does {t} have in total?',f'{v} + ({v} + {k})',2*v+k),(f'{t} plans to run {h} extra miles each week in addition to the usual distance. How many miles will {t} run in {k} weeks under this plan?',f'({v} + {h}) * {k}',(v+h)*k)][f]
   for kind,q in [('pair',make(A,a)+' '+make(B,b)+' '+tail),('single',make(t,v)+' '+tail),('expr','What is the value of '+expr+'?')]:
    rows.append(dict(id=f'{p}-{swap}-{kind}',family=f,target=i%2,swap=swap,p=p,kind=kind,question=q,gold=str(g),expr=expr))
assert len(rows)==1440
for i in range(0,len(rows),6):
 u=rows[i:i+6];assert u[0]['gold']!=u[3]['gold'] and sorted(u[0]['question'].split())==sorted(u[3]['question'].split())
rng.shuffle(rows)
payload=json.dumps(rows,indent=1).encode()
assert hashlib.sha256(payload).hexdigest()=='7f8318fadc16f33244e762ddf2c0a0ac13c729ca5f523d7f856b32a3796c1fad'
Path(__file__).with_name('cases.json').write_bytes(payload)
