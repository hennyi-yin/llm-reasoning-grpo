exec(open('high.py').read().split('for arm in')[0])
def choose(samples,q):
 # No reference, no correctness flag. Numeric candidates only.
 ans=[Decimal(z[4]) if z[4]!=None else None for z in samples]
 ids=[i for i,x in enumerate(ans) if x!=None]
 if not ids:return [0]*4
 mids=[{n for n in nums(s[5].split('\\boxed')[0]) if n>=10 and n not in q and n!=a} for a,s in zip(ans,samples)]
 votes=Counter(ans[i] for i in ids);support=Counter(x for i in ids for x in mids[i])
 def score(i):return sum(support[x]-1 for x in mids[i])
 return [max(ids,key=f) for f in (lambda i:votes[ans[i]],score,lambda i:(votes[ans[i]],score(i)),lambda i:len(mids[i]))]
for arm in ['base','archive_sft','direct','old']:
 rows=sum([json.load(gzip.open(f'data22/{arm}-{j:03}.json.gz'))['rows'] for j in range(0,500,50)],[])
 for k in (8,32):
  out=[]
  for i,r in enumerate(rows):
   one=[]
   for j in range(0,32,k):
    z=r['samples'][j:j+k];ix=choose(z,Q[i]);one.append([z[t][0] for t in ix])
   out.append(np.mean(one,axis=0))
  x=np.array(out);print(arm,k,x.mean(0),ci(x[:,1]-x[:,0]),ci(x[:,2]-x[:,0]))
