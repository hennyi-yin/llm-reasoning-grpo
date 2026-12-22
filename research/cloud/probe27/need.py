from adherence import *
from trace import trace
M=json.load(open('out4.json'));T={}
for a,V in M.items():
 d=outputs(a);Y=[]
 for p in range(384):
  for g in [0,1]:
   s=f'{p}-{g}-';q=D[s+'short']['question'];need=set(map(int,re.findall(r'\d+',q)));diff=set(map(int,re.findall(r'\d+',D[s+'00']['question'])))-need
   assert diff
   def classify(k):
    i=s+k;o=trace(d[i],V[i][5]);return 0 if V[i][0] else 1 if not o else 2 if diff&o else 3 if need-o else 4
   y,z=classify('00'),classify('short');Y.append([int(y==j) for j in range(5)]+[int(z==j) for j in range(5)])
 T[a]=np.array(Y);print(a,T[a].sum(0))
for u,v in [('direct','old'),('base','archive_sft')]:
 h=T[u][:,5]*T[v][:,5];print('both short',h.sum());print(*[(T[a][:,:5]*h[:,None]).sum(0) for a in (u,v)])
 for z in ((T[v][:,:5]-T[u][:,:5])*h[:,None]).T:print(ci(z))
