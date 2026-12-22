from extra33 import *
for a in V:
 d=read(a)[0];rows=[]
 for i in I:
  if family(i)>=5:continue
  x,y=G[i],G[flip(i)];z=val(a,i);s=d[i]['text'];u,v=H[i].split('. ')[:2];h=int(i[-1])^int(i[-2]);n,m=[p.split()[0] for p in ([u,v] if h==0 else [v,u])]
  def named(n,x):return any(re.search(r'\b'+n+r'\b',l) and re.search(r'=\s*\$?'+str(x)+r'(?![\d.]*\d)',l) for l in s.splitlines())
  fail=not ok(a,i);both=named(n,x) and named(m,y);plus=fail and z==x+y;minus=fail and z in (x-y,y-x);ag=plus or minus
  eq=ag and any(re.search(r'(?<![\d.])'+str(b)+r'\s*'+op+r'\s*'+str(c)+r'\s*=\s*'+str(int(z))+r'(?!\d)',s) for b,c in [(x,y),(y,x)] for op in ([r'\+'] if plus else ['-']) if (b+c if plus else b-c)==z)
  rows.append([family(i),h,int(fail),plus,minus,ag,eq,eq and both,fail and both,fail and named(n,x),fail and ok(a,flip(i,2)),ag and ok(a,flip(i,2)),fail and ok('direct',i),ag and ok('direct',i),eq and both and ok('direct',i),fail and rival(a,i),fail and z in mix(i)])
 X=np.array(rows,int);print(a)
 for k in [X,X[X[:,1]==0],X[X[:,1]==1]]+[X[X[:,0]==f] for f in range(5)]:print(*k[:,2:].sum(0))
 np.savetxt(a+'.counts',X,fmt='%d')
