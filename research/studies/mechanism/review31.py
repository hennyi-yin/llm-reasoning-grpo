import csv,json,re,sys
T={(a,i):s for a,i,c,t,l,s in json.load(open('../../probe/test.json'))}
Q=list(map(json.loads,open('test.jsonl')))
for v in csv.DictReader(open('official31.csv')):
 if v['arm']!=sys.argv[1] or not int(v[sys.argv[2]]):continue
 i=int(v['id']);g=v['gold'];s=T[v['arm'],'test-'+str(i)].replace(',','').replace('\n',' ')
 m=re.search(r'=\s*\$?\s*\+?'+re.escape(g)+r'(?!\d|\.\d)',s)
 if m:print(i,Q[i]['question'][-65:],s[max(m.start()-34,0):m.end()+64],s[-18:])
