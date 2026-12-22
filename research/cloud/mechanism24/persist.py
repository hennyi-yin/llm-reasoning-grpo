from audit import *
refs=json.load(open('dev22.json'))
assert len(refs)==500
if ids:assert ids==[(r['id'],r['gold'],r['question']) for r in refs]
step=np.array([r['answer'].count('<<') for r in refs]); print('step bins',Counter(step))
inter=[{number(v) for v in re.findall(r'<<[^>]*?=([^>]+)>>',r['answer'])}-{None,number(r['gold'])} for r in refs]
W={};R={};D={}
for a in P:
 rows=sum((json.load(gzip.open(root/f'{a}-{i:03}.json.gz'))['rows'] for i in range(0,500,50)),[])
 W[a]=[];R[a]=[];D[a]=[]
 for i,r in enumerate(rows):
  z=r['samples'];g=number(r['gold']);nums=[number(s[4]) for s in z]
  assert all(bool(c[0])==(k!=None and abs(k-g)<Decimal('1e-6')) for k,c in zip(nums,z))
  w=[None if s[0] else k for k,s in zip(nums,z)];W[a].append(w)
  cnt=Counter(x for x in w if x!=None)
  repeat=sum(v*(v-1) for v in cnt.values())/(32*31)
  R[a].append([sum(cnt.values())/32,repeat,sum(k in inter[i] for k in w)/32,max(cnt.values(),default=0)/32,sum(s[1] for s in z)/32])
  D[a].append(len(set(s[5] for s in z)))
 R[a]=np.array(R[a]); print('wrong,collision,intermediate,max_wrong,format',a,R[a].mean(0).round(4),'unique strings',np.mean(D[a]))
for a,b in [('base','archive_sft'),('direct','old')]:
 if b not in P or a not in P:continue
 print(a,b,'wrong collision diff,intermediate diff',*[ci(R[b][:,i]-R[a][:,i]) for i in (1,2)])
 for u in (step<=2,step==3,step>=4):
  d=F[a]['p1']-F[b]['p1'];print('by steps',u.sum(),np.round([k[u].mean() for k in (F[a]['p1'],F[b]['p1'],d)],4),ci(d*u))
if len(W)==4:
 for a,b in [A[:2],A[1::-1]]:
  pre=[];post=[];active=[]
  for i in range(500):
   gap=[0.,0.,0.]
   for j in [0,1]:
    x,y=[Counter(k for k in W[m][i][j::2] if k!=None) for m in (a,b)]
    dif=y-x
    if not dif:continue
    k=sorted(dif,key=lambda u:(-dif[u],u))[0]
    gap[2]+=.5
    for idx,(u,v) in enumerate([(a,b),(A[A.index(a)+2],A[A.index(b)+2])]):
     gap[idx]+=(W[v][i][1-j::2].count(k)-W[u][i][1-j::2].count(k))/32
   pre.append(gap[0]);post.append(gap[1]);active.append(gap[2])
  print('wrong enriched in',b,'n',sum(active),'pre',ci(pre),'post',ci(post),'change',ci(np.subtract(post,pre)))
import hashlib
if ids:assert hashlib.sha256(','.join(r[0] for r in ids).encode()).hexdigest()=='0a636759bb1ca8fd9d98cb22a0f94b8f7fbe64dbbcd439c06f3e0eb2d2c0a139'
same=[20,30,46,62,76,112,159,165,186,192,198,232,233,234,235,259,260,270,282,298,306,359,377,381,400,403,410,441,442,454,458,462,466,478,480,486,494]
locked=[8,10,20,27,30,32,34,46,47,48,52,62,70,74,76,79,97,112,118,127,140,149,159,162,165,186,192,193,198,199,207,213,218,220,232,233,234,235,239,240,242,249,259,260,261,263,266,270,282,298,303,305,306,310,312,319,331,334,338,355,358,359,365,377,380,381,383,400,403,410,439,441,442,454,458,462,466,474,478,480,481,483,486,493,494]
assert set(same)<=set(locked) and len(set(locked))==85 and len(set(same))==37
for m in P:
 for ix in [locked,same]:
  ns=P[m][ix].sum(1);print(m,len(ns),int(ns.sum()),'hit',int((ns>0).sum()),'vote',int(F[m]['vote'][ix].sum()),'p8',round(F[m]['p8'][ix].mean(),4),'mix',round(F[m]['mixed'][ix].mean(),4))
