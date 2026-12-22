import re,json,collections
from pathlib import Path
D={(a,int(i.split('-')[-1])):(int(c),s) for a,i,c,t,l,s in json.load(open('../../probe/test.json')) if a in ('grpo','ablation','sft','base')}
Q=list(map(json.loads,open('test.jsonl')))
def split(s):
 return re.findall(r'<<([^=]+)=([0-9]+)>>',s.replace(',','').replace(' ',''))
W={}
for i,q in enumerate(Q):
 E=split(q['answer'])
 if len(E)<3:continue
 m=re.fullmatch(r'(\d+)([+*/-])(\d+)',E[-1][0])
 if not m:continue
 x,o,y=m.groups()
 if x==y or not {x,y}<={v for _,v in E[:-1]} or E[-1][1]!=q['answer'].split('####')[-1].strip().replace(',',''):continue
 W[i]=(int(x),o,int(y),int(E[-1][1]))
if __name__=='__main__':
 print(len(W),collections.Counter(o for x,o,y,g in W.values()))
 for i in list(W)[:10]:print(i,Q[i]['question'],W[i])
