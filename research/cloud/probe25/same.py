exec(open('rhs.py').read().split('for a in sys.argv')[0]);R=json.load(open('results-4.json'));M={};Y={}
for a in R:
 D={x['id']:x['text'] for f in Path('data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']};M[a]=[]
 for p in range(600):
  i=f'{p}-none';m=Q[i]['mid'];z=rhs(D[i]);M[a].append([m in z,z[:1]==[m]])
 M[a]=np.array(M[a]);Y[a]=np.array(R[a]['none'])[:,0]
for a,b in [('direct','old'),('base','archive_sft')]:
 for j in (0,1):
  for u,v in [(1,1),(1,0),(0,1),(0,0)]:
   t=(M[a][:,j]==u)&(M[b][:,j]==v);print(a,j,u,v,t.sum(),Y[a]@t,Y[b]@t,ci(t*(Y[a]-Y[b])))
X=Y['base']-Y['archive_sft'];Z=Y['direct']-Y['old'];print('change',ci(Z-X));print('table')
for i in [-1,0,1]:print(i,[sum((X==i)&(Z==j)) for j in [-1,0,1]])
