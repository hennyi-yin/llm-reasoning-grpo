import csv,random
T=list(csv.DictReader(open('replay32.csv')))
d,s=[{int(x['id']):x for x in T if x['arm']==a} for a in ['ablation','grpo']]
for p in ['','prop']:
 def delta(x):return int(x[p+'fix'])-int(x[p+'harm'])
 v=[delta(s[i])-delta(d[i]) for i in range(1319)]
 r=random.Random(3201);b=sorted(sum(r.choices(v,k=1319))/13.19 for _ in range(10000))
 print(p,sum(v),round(b[249],2),round(b[9749],2))
for a,b in [(d,s),(s,d)]:
 I=[i for i in a if int(a[i]['correct']) and not int(b[i]['correct'])]
 print(len(I),*[sum(int(b[i][k]) for i in I) for k in ['parsed','err','fix','propfix']])
