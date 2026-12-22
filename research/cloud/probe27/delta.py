from adherence import *
M=json.load(open('out'+sys.argv[1]+'.json'));R={};Zr=json.load(open('routescores.json')) if Path('routescores.json').exists() else None
for a,V in M.items():
 rows=[]
 for p in range(384):
  for g in range(2):
   for x in '01':
    k,l=(x+'0',x+'1') if not g else ('0'+x,'1'+x)
    v,w=[V[f'{p}-{g}-{i}'][5] for i in [k,l]];u,o=[to_decimal(D[f'{p}-{1-g}-{i}']['gold']) for i in [k,l]]
    assert o!=u
    ok='NA' not in (w,v);dy=to_decimal(w)-to_decimal(v) if ok else 0
    rows.append([int(not ok),int(dy!=0),int(dy==o-u),int(dy==u-o),int(dy!=0 and abs(dy)!=abs(o-u))])
 R[a]=np.array(rows).reshape(16,96,5);print(a,R[a].sum((0,1)))
for u,v in [('old','direct'),('archive_sft','base')]:
 if u in R:
  for t in (R[u]-R[v]).transpose(2,0,1):print(u,ci(t))
for p in range(384):
 for g in range(2):
  s=f'{p}-{g}-';i=s+'00';j=s+('01' if not g else '10');d,b=M['direct'],M['old']
  if d[i][0] and d[j][0] and not b[i][0] and b[i][5]!=b[j][5] and 'NA' not in [b[i][5],b[j][5]] and d[s+'short'][0] and b[s+'short'][0] and (not Zr or all(Zr[a][s+k][0] for a in ['direct','old'] for k in ['choose','reverse'])):
   print(i,D[i]['question'],D[i]['gold'],b[i][5],b[j][5]);break
