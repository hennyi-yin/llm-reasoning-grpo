from check32 import *
V=json.load(open('bits'+sys.argv[1]+'.json'));A=list(V)
def y(a,i,k):return V[a][i+'_'+k]
def items(a,i):return ''.join(str(y(a,i,k)) for k in K)
for a,b in [('old','direct'),('direct','old'),('archive_sft','base'),('base','archive_sft')]:
 if a not in A or b not in A:continue
 for k in ['raw','join']:
  L=[i for i in I if not y(a,i,k) and y(b,i,k)]
  J=[i for i in L if y(a,i,'one') and y(a,i,'two')]
  print(a,k,'losses',len(L),'both skills',len(J),'math',sum(y(a,i,'math') for i in J),'named',sum(y(a,i,'named') for i in J),'given',sum(y(a,i,'given') for i in J),'ids',*J)
for a in A:
 d,_=load(a)
 print(a,'raw flips',[i for i in I if y(a,i,'raw')!=y(a,i,'repeat')],'sub answers final',sum(to_decimal(last_boxed(d[i+'_sub']['text']))==M[i][4] for i in I),'join returns mid',sum(to_decimal(last_boxed(d[i+'_join']['text']))==M[i][2] for i in I))
 print(a,'cut',[(k,sum(d[i+'_'+k]['stop']=='length' for i in I)) for k in K if any(d[i+'_'+k]['stop']=='length' for i in I)])
