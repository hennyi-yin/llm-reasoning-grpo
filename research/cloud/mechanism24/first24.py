exec(open('mechanism.py').read().split("print('eligible'")[0])
def gold(s):return -1 if "-" in s or len(nums(s))!=1 else nums(s)[0]
for cutoff in (10,2):
 J=[i for i,r in enumerate(refs) if gold(str(r['gold']))>=cutoff and gold(str(r['gold'])) not in Q[i] and any(m>=cutoff for m in M[i])]
 print(cutoff,len(J));A={}
 for arm in ['base','archive_sft','direct','old']:
  rows=sum([json.load(gzip.open(f'data22/{arm}-{j:03}.json.gz'))['rows'] for j in range(0,500,50)],[])
  mat=[]
  for i in J:
   g=gold(str(refs[i]['gold']));m={n for n in M[i] if n>=cutoff};assert rows[i]['id']==refs[i]['id'];z=np.zeros(7)
   for y,_,l,stop,ans,t in rows[i]['samples']:
    a=set(nums(t.split('\\boxed')[0]));hit=ans is not None and Decimal(ans) in m
    k=0 if y else 1 if ans is None or stop!='stop' else 2 if g in a else 3 if hit else 4 if m<=a else 5 if next(n for n in M[i] if n>=cutoff) in a else 6
    z[k]+=1
   assert z.sum()==32;mat.append(z/32)
  A[arm]=np.array(mat);print(arm,np.round(A[arm].mean(0)*100,2))
 for u,v in [('archive_sft','base'),('old','direct')]:
  d=A[u]-A[v];print(u,[ci(x).tolist() for x in d.T],ci(d[:,5:].sum(1)))
