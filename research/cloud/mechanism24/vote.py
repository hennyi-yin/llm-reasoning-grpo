from audit import *
T={};G={}
for a in P:
 rows=sum((json.load(gzip.open(root/f'{a}-{i:03}.json.gz'))['rows'] for i in range(0,500,50)),[])
 for k in (1,3,8,16,32):
  scores=[];tokens=[]
  for r in rows:
   z=r['samples'];gold=number(r['gold']);cnt=[];cost=[]
   for j in range(0,33-k,k):
    block=z[j:j+k];vals=Counter(number(s[4]) for s in block if s[4]!=None)
    vote=vals.most_common(1)[0][0] if vals else None
    cnt.append(int(vote!=None and abs(vote-gold)<Decimal('1e-6')));cost.append(sum(s[2] for s in block))
   tokens.append(np.mean(cost));scores.append(np.mean(cnt))
  T[a,k]=np.array(tokens);G[a,k]=np.array(scores)
  print(a,k,round(np.mean(tokens),2),round(np.mean(scores)*100,2))
if len(P)==4:
 for k,h in [(1,3),(3,8),(8,32),(32,32)]:print('direct',k,'vs staged',h,ci(G['direct',k]-G['old',h]))
