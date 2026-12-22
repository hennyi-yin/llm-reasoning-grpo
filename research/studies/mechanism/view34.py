from branches34 import *
import csv,sys
L=[int(row['id']) for row in csv.DictReader(open('official34.csv')) if row['arm']=='grpo' and row['correct']=='0' and D['ablation',int(row['id'])][0]]
for i in L[int(sys.argv[1]):int(sys.argv[2])]:
 print(i,W[i],Q[i]['question'],D['grpo',i][1][:650],sep='\n')
