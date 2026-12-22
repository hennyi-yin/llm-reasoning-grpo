exec(open('followAudit.py').read().split('for a in [')[0]);H=json.load(open('follow-results.json'));T={r['id']:r for r in T}
H={a:{k:np.array(z) for k,z in v.items()} for a,v in H.items()};d,o=H.values();both=d['short']*o['short'];print('joint short',both.sum())
for k in ('control','unrelated','repeat','short'):
 x=d[k]-o[k];f=x.reshape(16,30).sum(1);print(k,d[k]@both,o[k]@both,boot(x*both),'loo',np.round([(x.sum()-f.max())/4.5,(x.sum()-f.min())/4.5],2))
for a in H:
 D={x['id']:x['text'] for f in Path('follow').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']}
 for k in ('control','unrelated','short'):
  Y=[];ex=[]
  for p in range(480):
   i=f'{p}-{k}';s=D[i];z=rhs(s);g=int(T[i]['gold']);v=to_decimal(last_boxed(s));bad=not H[a][k][p];cut=T[f'{p}-short']['question'];q=T[i]['question'];digits=list(map(int,re.findall(r'\d+',q)[len(re.findall(r'\d+',cut)):]))
   hit=bad and len(digits)==1 and v in (g+digits[0],g-digits[0],g*digits[0]);Y.append([bad,bad and z[:1]==[g],bad and g in z[:-1] and v==z[-1],hit,bool(digits),bad and bool(digits)])
   if hit and k=='unrelated':ex.append((p,q,s))
  print(a,k,np.sum(Y,0))
  if a=='old' and ex:print(ex[0])
