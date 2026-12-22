from trajectory import dev,stages,s
from collections import Counter
from src.extract import to_decimal
import csv
pred=[]
for folder in ['grpo','grpo_no_sft']:
    for k in range(50,601,50):
        with open(dev/folder/f'checkpoint-{k}.csv') as f:
            pred.append({int(r['id'].split('-')[1]):to_decimal(r['extracted_answer']) for r in csv.DictReader(f)})
with open('persistent.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['id','always_wrong_arm','sft_greedy_correct','wrong_numeric_count','modal_wrong','modal_count','correct_answer'])
    for i in sorted(s):
        a,b=[sum(d[i] for d in stages[j:j+12]) for j in [0,12]]
        if {a,b}!={0,12}:continue
        start=0 if a==0 else 12
        counts=Counter(d[i] for d in pred[start:start+12] if d[i]!=None)
        mode,n=counts.most_common(1)[0] if counts else ('',0)
        w.writerow([i,'main' if a==0 else 'direct',s[i],sum(counts.values()),mode,n,pred[12-start][i]])
for arm in ('main','direct'):
    subset=[r for r in csv.DictReader(open('persistent.csv')) if r['always_wrong_arm']==arm]
    print(arm,len(subset),Counter(r['modal_count'] for r in subset),Counter(r['wrong_numeric_count'] for r in subset))
