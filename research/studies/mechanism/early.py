from trace23 import *
from sys import path
path.insert(0,'../../repo')
from src.extract import last_boxed,to_decimal
for split in ['train','test']:
 for m in ('sdg' if split=='train' else 'bsdg'):
  c=Counter()
  for k,v in D.items():
   if not k.startswith(split) or k in skip: continue
   y,t=v[m];q=set(nums(v['q']));g=set(nums(v['a'].split('####')[-1]));ans=to_decimal(last_boxed(t))
   pairs=re.findall(r'<<([^<>]+)=([^<>]+)>>',v['a'])
   mid=set(x for _,s in pairs for x in nums(s))-g-q
   c['n']+=1;c['wrong']+=1-y
   if y:continue
   c['in_q']+=ans in q;c['in_mid']+=ans in mid;c['in_mid10']+=ans in mid and ans>=10
  print(split,m,c)
