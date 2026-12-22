import csv,json,re,random
L=list(csv.DictReader(open('official31.csv')))
D,S=[{int(x['id']):x for x in L if x['arm']==a} for a in ['ablation','grpo']]
for k in ['hit','eq','clean']:
 v=[int(S[i][k])-int(D[i][k]) for i in S];rng=random.Random(31);b=sorted(sum(rng.choices(v,k=len(v)))/13.19 for _ in range(10000));print(k,sum(v),round(b[249],2),round(b[9749],2))
for a,i,c,t,l,s in json.load(open('../../probe/test.json')):
 j=int(i[5:])
 if a!='grpo' or D[j]['correct']=='0' or S[j]['hit']=='0' or S[j]['eq']=='1' and j!=410:continue
 s=s.replace(',','').replace('\n',' ');m=re.search(r'(?<![.\d])'+S[j]['gold']+r'(?!\d|\.\d)',s)
 if m:print(j,S[j]['gold'],s[max(0,m.start()-20):m.end()+46])
