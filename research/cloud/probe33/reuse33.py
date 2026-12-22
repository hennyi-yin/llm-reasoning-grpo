from common import *
p=Path('../probe26');D=json.load(open(p/'cases.json'));I=sorted({x['source'] for x in D});assert len(I)==500
for a in A:
 W={x['id']:x['score'] for f in (p/'data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']};print(a,len(W));assert len(W)==4000
 for k in ['words','code','count','none']:
  l='late'+k if k!='none' else 'repeat';X=np.array([[W[i+'-'+j] for j in [k,l]] for i in I]);print(k,*X.sum(0),sum(X[:,0]>X[:,1]),sum(X[:,1]>X[:,0]))
