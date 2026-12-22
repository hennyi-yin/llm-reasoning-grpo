import json,re
R=json.load(open('../mechanism24/dev22.json'))
def nums(t):return set(re.findall(r'\d+(?:\.\d+)?',t.replace(',','')))
U={}
for r in R:
 q=r['question'];x={n for n in nums(q)-nums(r['answer']) if float(n)>=2}
 if x:U[r['id']]=x
if __name__=='__main__':
 for i,r in enumerate(R):
  if r['id'] in U:print(i,','.join(U[r['id']]),r['question'])
