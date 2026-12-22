import csv,random,math,statistics
from verify29 import *
T=list(csv.DictReader(open('scores29.csv')))
U=[r for r in T if r['set']=='ref']
for pattern in [r'\b(average|mean|per|each|ratio|rate|every)\b',r'\b(average|mean)\b',r'\b(per|each|every)\b']:
 groups=[[r for r in U if bool(re.search(pattern,q[int(r['id'])]['Problem']))==h] for h in (True,False)]
 V=[[int(r['direct'])-int(r['staged']) for r in group] for group in groups];rng=random.Random(2901)
 def avg(x):return sum(x)/len(x)
 a,b=V;z=sorted(avg(rng.choices(a,k=len(a)))-avg(rng.choices(b,k=len(b))) for _ in range(10000))
 print(pattern,[(len(x),sum(x)) for x in V],round(avg(a)-avg(b),3),round(z[249],3),round(z[9749],3))
