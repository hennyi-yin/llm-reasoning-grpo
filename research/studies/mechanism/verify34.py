import csv
rows=[]
for line in open('detail34.txt'):
 i,*R=line.split()
 for a,x in zip(['direct','staged','sft','base'],R):
  rows.append([int(i),a,*map(int,x.split('/'))])
for j,v in enumerate([[156,177,576,284,230],[114,205,548,265,227],[100,187,546,254,256],[169,163,565,285,211]]):
 assert [sum(x) for x in list(zip(*rows[j::4]))[2:]]==v
with open('scores34.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('train_id arm first12 last12 combine24 max12 merge_answer24'.split());w.writerows(rows)
print(len(rows))
