from stats import *
M=json.load(open('out4.json'));U={}
for a,V in M.items():
 Y=[]
 for p in range(384):
  for g in range(2):
   for x in '01':
    k,l=(x+'0',x+'1') if not g else ('0'+x,'1'+x);v,w=[V[f'{p}-{g}-{i}'] for i in [k,l]];ok=v[1]*w[1];f=ok*(v[5]!=w[5]);z=v[0]+w[0];Y.append([f,f*(z==1),f*(z==0),int(z==2),int(z==1),int(z==0),int(not ok)])
 U[a]=np.array(Y);print(a,U[a].sum(0))
for a,b in [('old','direct'),('archive_sft','base')]:
 print(a);[print(ci(z)) for z in (U[a]-U[b]).T]
