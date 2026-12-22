from branches34 import *
for i,q in enumerate(map(json.loads,open('train.jsonl'))):
 E=split(q['answer']);s=q['question']
 if len(E)!=3 or len(s)>265:continue
 (a,x),(b,y),(c,z)=E
 if c not in [x+'+'+y,x+'-'+y,y+'-'+x,y+'+'+x]:continue
 if not all(re.fullmatch(r'\d+[-*/+]\d+',v) for v in (a,b)):continue
 if x in re.findall(r'\d+',b) or min(int(x),int(y))<3 or len({int(x),int(y),abs(int(x)-int(y))})<3:continue
 print(i,s,x,y)
