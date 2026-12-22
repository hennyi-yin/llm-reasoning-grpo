from extra33 import *
for a in V:
 d=read(a)[0];W=[]
 for i in I:
  if family(i)>=5:continue
  x,y=G[i],G[flip(i)];z=val(a,i);s=d[i]['text'];h=int(i[-1])^int(i[-2]);wrong=not ok(a,i)
  s=re.sub(r'\\text\{[^{}\d]*\}|\b(?:cups|cookies|dollars|beads|mph|miles per hour|non-red beads)\b|\$',' ',s)
  def proof():
   for m in re.finditer(r'(?<![.\d])(\d+)\s*([+-])\s*(\d+)\s*=\s*(-?\d+)(?!\d|\.\d)',s):
    b,op,c,j=m.groups();b,c,j=map(int,(b,c,j))
    if {b,c}=={x,y} and j==z and (b+c if op=='+' else b-c)==z:
     return 1+int(all(re.search(r'=\s*'+str(t)+r'(?!\d|\.\d)',s[:m.start()]) for t in (x,y)))
   return 0
  ag=wrong and z in (x+y,x-y,y-x);e=proof() if ag else 0
  W.append([family(i),h,wrong,ag,e>0,e==2,e==2 and ok(a,flip(i,2)),ag and ok(a,flip(i,2)),ag and ok('direct',i),e==2 and ok('direct',i)])
 X=np.array(W,int);np.savetxt(a+'.proof',X,fmt='%d');print(a)
 for k in [X,X[X[:,1]==0],X[X[:,1]==1]]+[X[X[:,0]==f] for f in range(5)]:print(*k[:,2:].sum(0))
