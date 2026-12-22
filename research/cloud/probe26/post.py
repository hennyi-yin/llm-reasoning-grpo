from stats import *
Z=load('main');T=load('follow')
for a in T:Z[a].update(T[a])
X=arr(Z);V=arr(Z,7);H=arr(Z,4);D=X['direct'];O=X['old'];G={k:D[k]-O[k] for k in D};mask=D['cut']>=0
print('cut subset',mask.sum(),[S[i] for i in np.flatnonzero(mask)])
for a in T:
 x=X[a];v=V[a];print(a,'cut',[(k,x[k][mask].sum()) for k in ['none','repeat','cut']]);print('changed',[(S[i],x['none'][i].item(),x['repeat'][i].item(),x['cut'][i].item()) for i in np.flatnonzero(mask&(x['cut']!=x['none']))]);
 for k in ('count','latecount'):
  b='redo'+k;c='swap'+k;ref=v[k];repeat=(v[b]!=ref).astype(int);alt=(v[c]!=ref).astype(int)
  print(k,'answer changes repeat swap extra',sum(repeat),sum(alt),ci(alt-repeat),'correct flips',sum(x[b]!=x[k]),sum(x[c]!=x[k]),'mentions',sum(H[a][b]),sum(H[a][c]))
 for k in ['none','count']:
  p=x['focus'+k];q=x['care'+k];print(k,'focus-care',ci(p-q),'focus-raw',ci(p-x[k]))
for k in ('none','count'):
 print('focus extra gain',k,ci(G['care'+k]-G['focus'+k]),'vs raw',ci(G[k]-G['focus'+k]))
print('differential rescue',ci((G['carecount']-G['focuscount'])-(G['carenone']-G['focusnone'])))
for k in ('count','latecount'):
 def delta(a):
  v=V[a];return (v['swap'+k]!=v[k]).astype(int)-(v['redo'+k]!=v[k]).astype(int)
 print('swap interaction',k,ci(delta('old')-delta('direct')))
