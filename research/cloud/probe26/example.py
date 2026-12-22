from leak import *
E=load('follow');Z=load('main');X=arr(Z);F=rates(True,'old');v=arr(E,7)['old'];W=json.load(open('follow.json'));D={x['id']:x['text'] for f in Path('follow').glob('old-*.gz') for x in json.load(gzip.open(f))['rows']};M={r['id']:r for r in W}
for i,key in enumerate(S):
 if not (F['redocount'][i] and F['swapcount'][i] and X['old']['none'][i] and X['old']['repeat'][i] and X['direct']['none'][i] and X['direct']['repeat'][i] and v['redocount'][i]!=v['swapcount'][i]):continue
 print(key,R[i]['question'],R[i]['gold']);print([(k,Z['old'][k][i][7],Z['direct'][k][i][7]) for k in ('words','code','count')]);
 for k in ('redocount','swapcount'):
  j=key+'-'+k;print(M[j]['decoy'],E['direct'][k][i][7],D[j][:420])
