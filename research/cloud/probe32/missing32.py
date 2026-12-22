from check32 import *
for a in A[:3]:
 d,_=load(a);print(a)
 for k in ['raw','one','two','join','given','math','named','num']:
  miss=cut=ok=bonus=0
  for i in I:
   r=i+'_'+k;x=d[r];s=x['text'].strip();ok+=x['score'];cut+=x['stop']=='length'
   if to_decimal(last_boxed(s)) is None:
    miss+=1;line=s.splitlines()[-1] if s else '';ns=re.findall(r'(?<![\d.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',line)
    if x['stop']=='stop' and len(ns)==1 and '=' not in line:bonus+=int(to_decimal(ns[0])==to_decimal(D[r]['gold']))
  print(k,ok,miss,cut,bonus)
