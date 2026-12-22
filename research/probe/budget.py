from run import *
from itertools import permutations
data=defaultdict(list)
for r in csv.DictReader(open('extra_answers.csv')):
    data[r['id']].append((to_decimal(r['answer']),int(r['correct']),bool(r['unused']) and bool(r['answer'])))
rate=sum(f for z in data.values() for v,c,f in z)/3488
diff=[]; baseline=[]
for i,z in data.items():
    p=sum(c for _,c,_ in z)/8
    three=0
    for trio in permutations(z,3):
        ans=choose([(v,False) for v,c,f in trio])[0]
        three+=int(any(c and v==ans for v,c,f in trio))/336
    alt=p+(three-p)*rate/2
    retry=sum(y if f else c for (_,c,f),(_,y,_) in permutations(z,2))/56
    baseline.append(alt)
    diff.append(retry-alt)
print(rate,sum(baseline)/len(data),ci(diff))
