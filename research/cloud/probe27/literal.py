from adherence import *
from decimal import Decimal
M=json.load(open('out4.json'))
for a,V in M.items():
 d=outputs(a);Y=[]
 for x in S:
  i=x+'-raw';g=to_decimal(D[i]['gold']);w=1-V[i][0];s=d[i].split('\\boxed')[0].replace(',','');lit=g in map(Decimal,re.findall(r'\d+(?:\.\d+)?',s));eq=g in map(Decimal,re.findall(r'=\s*\$?\s*(\d+(?:\.\d+)?)',s));Y.append([w,w*lit,w*eq])
 print(a,np.array(Y).sum(0),np.where(np.array(Y)[:,2])[0].tolist())
