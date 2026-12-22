import json,re
Q=json.load(open('cases.json'));D={q['id']:q for q in Q};assert len(Q)==len(D)==7376
for p in range(384):
 f=p//24;flip=p%2
 for z in ['00','01','10','11','short','goal','plan']:
  for g in [0,1]:
   r=D[f'{p}-{g}-{z}'];s=r['question'].splitlines()[-1].split('. ');assert len(s)==(3 if z=='short' else 4)
   if z in ('goal','plan'):assert r['question'].splitlines()[-1]==D[f'{p}-{g}-00']['question']
   x,y=map(int,re.findall(r'\d+',s[0]));extra=s[1] if z=='short' else s[1+(flip^g)];v=list(map(int,re.findall(r'\d+',extra)));n=v[0];u=x+y;t=x*y;l=x-y;w=x//y
   a=[u*n,t*n,l*n,2*(w+n if g else w-n),u+(u+n if g else u-n),l*n,w*n+sum(v[1:]),u*n,(y-n if g else y+n)*x,(y+u-n if g else x+u+n),2*(y//x)-n,l*n*2,(w+n)*y,t*n,l*n,u+u+n][f]
   assert int(r['gold'])==a,(p,z,g,s,a,r)
   if z.isdigit():
    assert s[:-1]==D[f'{p}-{1-g}-{z}']['question'].split('. ')[:-1]
    assert D[f'{p}-{g}-{z[0]+str(1-int(z[1]))}']['gold']==r['gold'] if g==0 else D[f'{p}-{g}-{str(1-int(z[0]))+z[1]}']['gold']==r['gold']
for r in json.load(open('../mechanism24/dev22.json')):
 for k in ['raw','goal','plan','care']:
  q=D[r['id']+'-'+k];assert q['question'].endswith(r['question']) and q['gold']==str(r['gold'])
print('verified',len(Q))
