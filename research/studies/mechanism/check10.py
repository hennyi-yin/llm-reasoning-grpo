from trace23 import *
for split in ['train','test']:
 for a,b in ([('d','g')] if split=='train' else [('d','g'),('b','s')]):
  scores=[]
  for k,v in D.items():
   if k in skip or not k.startswith(split):continue
   q=set(nums(v['q']));gold=set(nums(v['a'].rsplit('####',1)[1]))
   mids=set(n for s in re.findall(r'<<[^<>]+=([^<>]+)>>',v['a']) for n in nums(s) if n>=10 and n not in q|gold)
   if len(mids)<2:continue
   hit=[]
   for m in [a,b]:
    y,t=v[m]
    z=list(dict.fromkeys(n for n in nums(t.split('\\boxed')[0]) if n>=10 and n not in q))
    hit.extend([int(mids<=set(z)),int(mids<=set(z[:4])),y,len(z)])
   scores.append(hit)
  X=np.array(scores)
  print(split,a,b,len(X),X.sum(0),[ci(x) for x in (X[:,:3]-X[:,4:7]).T])
  for u,w in [(1,1),(1,0),(0,1),(0,0)]:
   z=X[(X[:,0]==u)&(X[:,4]==w)]
   print(u,w,len(z),z[:,[2,6]].sum(0))
