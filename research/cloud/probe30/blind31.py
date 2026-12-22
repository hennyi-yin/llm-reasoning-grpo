from common import *
r=json.load(open('trace.json'));L=[]
for v in r:
 k,a,i,g,ok,hit,eq=v[:7]
 if k not in [26,28,30] or ok or not hit or a not in A[:2]:continue
 s=v[-1].replace(',','').replace('\n',' ');m=re.search(r'(?<![.\d])'+g+r'(?!\d|\.\d)',s)
 if not m:continue
 L.append((k,i,g,a,eq,s[max(0,m.start()-54):m.end()+85],s[-22:]))
random.Random(31).shuffle(L);json.dump(L,open('blind31.json','w'))
for j,(k,i,g,a,e,s,z) in enumerate(L):print(j,k,i.split('-')[-2] if '-' in i else i[:4],g,s,z if not s.endswith(z) else '')
