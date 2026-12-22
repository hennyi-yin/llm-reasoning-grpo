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
