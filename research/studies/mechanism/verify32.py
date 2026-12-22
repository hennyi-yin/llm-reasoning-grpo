from analyze32 import *
import csv,math
K='raw repeat sub control role num named math tail step one two join given'.split()
A=['direct','old','archive_sft','base'];B=bytes.fromhex(Path('compact32.txt').read_text())
assert hashlib.sha256(B[:252]).hexdigest()=='4bd7daa46442440a60d39a883652b279d9cd2f40456e0c215bd6179701ad7d7e'
assert hashlib.sha256(B[252:]).hexdigest()=='3ec5be40eda40fa550896e58ff41eb1e18d12971c78cdaf87d5e60bb0075fe4d'
bits=iter(''.join(format(n,'08b') for n in B));I=list(M)
V={a:{i+'_'+k:int(next(bits)) for k in (K[:10] if a=='base' else K) for i in M} for a in A}
assert next(bits,None)==None
with open('scores32.csv','w') as f:
 w=csv.writer(f);w.writerow(['MathQA_dev_index','family','condition','gold',*A])
 for i in M:
  for k in K:w.writerow([i,M[i][0],k,M[i][2] if k in ['sub','step','one'] else M[i][4],*[V[a].get(i+'_'+k,'') for a in A]])
report({a:{r['id']:V[a][r['id']] for r in Q} for a in A})
def S(a,k):return {i for i in I if V[a][i+'_'+k]}
d,s=A[:2];u=S(d,'one')&S(d,'two');v=S(s,'one')&S(s,'two')
for k in ['raw','repeat','join','given']:
 L=(S(d,k)-S(s,k))&u&v;R=(S(s,k)-S(d,k))&u&v;n=len(L)+len(R)
 print(k,len(u&v),L,R,min(1,2*sum(math.comb(n,j) for j in range(min(len(L),len(R))+1))/2**n))
for a in A[:3]:
 r=S(a,'raw');x=S(a,'one');y=S(a,'two');z=S(a,'tail')
 print(a,len(x&y),len(x&y-r),len(r-y),len(z-y),len(y-z))
for a,b in [(d,s),(s,d)]:
 L=S(a,'raw')-S(b,'raw');print('raw loss',b,L,'both',L&S(b,'one')&S(b,'two'),'first only',(L&S(b,'one'))-S(b,'two'),'second only',(L&S(b,'two'))-S(b,'one'))
for ks in [('step','tail'),('one','two'),('one','two','step','tail'),('one','two','math')]:
 J=set(I)
 for a in [d,s]:
  for k in ks:J &= S(a,k)
 print(ks,len(J),[(k,len(J&S(d,k)),len(J&S(s,k))) for k in ['raw','math','join','named']])
for a in A[:3]:
 print(a,'full equations fail but both terms correct',sorted((S(a,'step')&S(a,'tail'))-S(a,'math')))
 print('raw loss decomposition',[(i,''.join(str(V[a][i+'_'+k]) for k in ['one','two','step','tail','math','join','named'])) for i in sorted(S(d,'raw')-S(s,'raw'))])
