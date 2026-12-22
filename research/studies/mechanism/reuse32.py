import csv,collections
d=collections.defaultdict(dict)
for r in csv.DictReader(open('scores29.csv')):
 if r['set']=='main':d[r['id']][r['condition']]=tuple(int(r[k]) for k in ['direct','staged','sft'])
for p in ['subraw','subunit','subscope']:
 for v in [(1,1),(1,0),(0,1),(0,0)]:
  I=[r for r in d.values() if r[p][:2]==v]
  print(p,v,len(I),*[tuple(map(sum,zip(*(r[k] for r in I)))) for k in ['raw','repeat','scope']])
