from branches34 import *
import csv,re
for row in csv.DictReader(open('official34.csv')):
 i=int(row['id'])
 if row['arm']=='ablation' and row['correct']=='0' and D['grpo',i][0]:
  s=D['ablation',i][1]
  print(i,W[i],Q[i]['question'][:265], ' '.join(t.strip() for t in s.splitlines() if '=' in t or 'boxed' in t)[-405:])
