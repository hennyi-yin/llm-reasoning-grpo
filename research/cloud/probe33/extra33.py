import itertools
from common import *
V=json.load(open('scores'+sys.argv[1]+'.json'));I=sorted(V['direct']);G={x['id']:int(x['gold']) for x in Q};H={x['id']:x['question'] for x in Q}
def flip(i,d=1):return i[:-d]+str(1-int(i[-d]))+i[len(i)-d+1:]
def val(a,i):return to_decimal(V[a][i][-1]) if V[a][i][-1]!='NA' else None
def ok(a,i):return V[a][i][0]
def rival(a,i):return val(a,i)==G[flip(i)]
def family(i):return int(i[2])
def mix(i):
 f=family(i);h=int(i[-1])^int(i[-2]);q=H[i].split('. ');nums=lambda s:list(map(int,re.findall(r'\d+',s)))
 X,Y=nums(q[h]),nums(q[1-h]);x,y=X[0],Y[0];s=set()
 if f<=4:
  for z in itertools.product(*zip(X,Y)):
   if z in (tuple(X),tuple(Y)):continue
   a,b=z[:2];s.add([a-b,a*b,a/b, (z[-1]-a*b), (a*b-z[-1])][f])
 if f==5:s.update([nums(q[2])[0]/2])
 if f==6:s.update((nums(q[2])[0]+2)*u for u in (x,y))
 if f==7:s.update((x,y))
 if f==8:s.update(4*u for u in (x,y))
 if f==9:s.update(3*u for u in (x,y))
 return s-{G[i],G[flip(i)]}-set(nums(H[i]))
if __name__=='__main__':
 for a,b in [('old','direct'),('direct','old'),('archive_sft','base'),('base','archive_sft')]:
  if b not in V:continue
  for F in [range(5),range(5,10)]:
   W=[i for i in I if family(i) in F and not ok(a,i) and ok(b,i)]
   print(a,F.start,len(W),sum(rival(a,i) for i in W),sum(val(a,i) in mix(i) for i in W),sum(ok(a,flip(i)) for i in W),sum(any(ok(a,flip(i,d)) for d in [2,3]) for i in W),sum(all(ok(b,i[:-2]+str(j)+i[-1]) for j in range(2)) and ok(a,flip(i,2)) for i in W))
