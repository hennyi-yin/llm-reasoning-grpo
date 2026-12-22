from common import *
Z=json.load(open('transfer31.json'));R=json.load(open('trace.json'));Q={r['id']:r for r in json.load(open('../probe25/corrected.json')) if r['kind']=='none'}
for f in [15,16]:
 for a in A[:3]:
  for flt in [False,True]:
   rows=[]
   for v in R:
    if v[:2]!=[25,a]:continue
    r=Q[v[2]];i=str(r['p']);m=str(r['mid']);z=Z[a][i]
    if r['family']!=f or flt and not all(Z[b][i]['sub'] and Z[b][i]['math'] for b in A[:2]):continue
    h=bool(re.search(r'=\s*'+m+r'(?!\d|\.\d|\s*[-+*/=])',v[-1].replace(',','')));rows.append([1,z['none'],z['sub'],z['math'],z['named'],z['role'],h,h and not z['none']])
   print(f,a,flt,np.sum(rows,0))
