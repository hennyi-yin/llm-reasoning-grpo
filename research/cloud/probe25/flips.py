exec(open('rhs.py').read().split('for a in sys.argv')[0])
for arm in sys.argv[1:]:
 D={x['id']:x['text'] for f in Path('data22').glob(arm+'-*.gz') for x in json.load(gzip.open(f))['rows']};assert len(D)==5400
 for k in ('none','role','named'):
  print(arm,k);T=[]
  for f in range(20):
   U=[]
   for p in range(30*f,30*f+30):
    i=f'{p}-{k}';q=Q[f'{p}-none'];m=q['mid'];g=int(q['gold']);s=D[i];z=rhs(s);a=to_decimal(last_boxed(s));w=a!=g;n=list(map(int,re.findall(r'\d+',q['question'])))
    alt=None
    if f==8:u,y,h,b,c=n;alt=(y*h+m*b)*c
    if f==9:u,h,y,c,b=n;alt=m*(h-c)+b
    if f==13:c,x,h,b=n;alt=(m+x-h)*b
    if f==15:c,x,h,b=n;alt=g+100
    U.append([w,w and m not in z,w and m in z and z[0]!=m,w and z[:1]==[m],alt!=None and alt!=g and alt==a,alt!=None and alt!=g and alt==a and m in z,w and (a==g+100 or a==g-100),z[:1]==[m]])
   T+=U
   if f in [8,9,13,15]:print(f,np.sum(U,0))
  print('all',np.sum(T,0))
