from partial import *
V={};F=set();D={x['id']:x for x in Q}
assert len(D)==2170
for a in A[:int(sys.argv[1])]:
 d,h=read(a);F.add(h);w=V[a]={}
 for i,x in d.items():
  s=x['text'];v=to_decimal(last_boxed(s));g=to_decimal(D[i]['gold']);r=x['score'];line=s.strip().splitlines()[-1] if s.strip() else '';ns=re.findall(r'(?<![\d.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',line)
  if v is None and x['stop']=='stop' and len(ns)==1 and '=' not in line:r=int(to_decimal(ns[0])==g)
  w[i]=[x['score'],r,int(v==None),int(x['stop']=='length'),x['n'],str(v) if v!=None else 'NA']
assert len(F)==1;print(F,len(V));json.dump(V,open("scoresP.json","w"));json.dump({a:d for a,d in V.items() if a!="base"},open("scores3.json","w"))
