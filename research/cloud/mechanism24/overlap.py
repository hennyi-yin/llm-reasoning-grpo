exec(open('high.py').read().split('for arm in')[0])
V={}
for arm in ['base','archive_sft','direct','old']:
 rows=sum([json.load(gzip.open(f'data22/{arm}-{j:03}.json.gz'))['rows'] for j in range(0,500,50)],[])
 V[arm]={}
 for i in I:
  b=defaultdict(list)
  for y,_,l,stop,ans,t in rows[i]['samples']:
   if stop!='stop' or ans==None:continue
   h=features(i,t);b[h[-1]].append(h[:4]+[y])
  V[arm][i]=b
for a,b in [('base','archive_sft'),('direct','old')]:
 X=[];parts=[]
 for i in I:
  u,v=V[a][i],V[b][i];h=[];w=[]
  for n in u.keys()&v.keys():
   h.append(np.mean(u[n],axis=0)-np.mean(v[n],axis=0));w.append(min(len(u[n]),len(v[n])))
  if w:X.append(np.average(h,axis=0,weights=w))
  def stat(d):
   r=np.array(sum(d.values(),[]));assert len(r)>0
   return np.array([np.mean((r[:,1]==j)*(r[:,4]==y)) for j in [0,1] for y in [0,1]])
  if u and v:parts.append(stat(u)-stat(v))
 print(a,'matched',len(X),[ci(d).tolist() for d in np.array(X).T]);print('deltas for missingWrong missingRight completeWrong completeRight',len(parts),np.round(np.mean(parts,axis=0)*100,2))
