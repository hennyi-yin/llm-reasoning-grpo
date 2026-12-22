from check32 import *
from collections import Counter
V=json.load(open('bits'+sys.argv[1]+'.json'));A=list(V)
for a in A:
 def ok(k):return {i for i in I if V[a][i+'_'+k]}
 u=set(I);x=ok('one');y=ok('two');z=ok('tail');r=ok('raw');j=ok('join');f=ok('given');b=x&y
 print(a,'two_fail',len(u-y),'tail_ok',len(z-y),'two_only',len(y-z),'raw_ok_two_fail',len(r-y),'raw_both_fail',len(b-r),'given rescues',len((b-j)&f),'breaks',len((b&j)-f))
 for h in ['raw','repeat','join']:
  other=A[A.index(a)^1];L={i for i in I if V[other][i+'_'+h]}-ok(h);print(h,len(L),Counter(('A' if i in x else '-')+('B' if i in y else '-') for i in L),'Bfail-tailpass',len((L-y)&z),'math-ok',len(L&ok('math')))
 print('subtask arithmetic',len(ok('step')&z),len((ok('step')&z)-r),'not returning full answer',len((u-y)-r))
