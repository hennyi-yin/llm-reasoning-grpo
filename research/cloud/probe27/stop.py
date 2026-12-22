from wronggoal import *
for a in V:
 d=outputs(a,'follow')
 for k in ['raw','goal','plan']:
  res=[]
  for j,i in enumerate(ix):
   for e in (0,1):
    v=f'{i}-{e}-1-{k}';s=d[v].split('\\boxed')[0].replace(',','');g=Q[v]['gold'];hit=re.search(r'=\s*\$?\s*'+g+r'(?!\d|\.\d)',s);z=W[a,k][j,e];res.append([int(hit!=None)*x for x in z]);
    if a=='old' and k=='raw' and z[1]:print('case',i,e,g,int(hit!=None),s[:180].replace('\n',' '))
  print('eq',a,k,np.sum(res,0))
