from leak import *
Z=load('main');E=load('follow');X=arr(Z);Y=arr(E);S0=X['direct'];O=X['old'];g=S0['none']-O['none'];pred=(X['base']['none']-X['archive_sft']['none'])
T={a:rates(True,a) for a in E};M={a:rates(False,a) for a in Z}
for a,z in T.items():
 for k in ['redocount','swapcount','redolatecount','swaplatecount','carecount','focuscount']:
  print(a,k,z[k].sum(),z[k]@(1-Y[a][k]))
for a in ['old','direct','archive_sft','base']:
 h=M[a]['count']-M[a]['words'];e=X[a]['words']-X[a]['count'];print('operand',a,ci(h),'harm split',sum(e*M[a]['count']),sum(e*(1-M[a]['count'])))
for a,b in [('direct','old'),('base','archive_sft')]:
 gap=X[a]['none']-X[b]['none'];harm=X[b]['words']-X[b]['count']-X[a]['words']+X[a]['count']
 net=(X[b]['words']-X[b]['count'])*M[b]['count']-(X[a]['words']-X[a]['count'])*M[a]['count'];print(a,'decomp',ci(net),ci(harm-net))
for a in T:
 h=sum(T[a][k] for k in ['redocount','swapcount','redolatecount','swaplatecount'])
 for z in [h==0,h==1,h>=2,h>=1]:
  print(a,z.sum(),'base sft d o',*[int(z@X[t]['none']) for t in ['base','archive_sft','direct','old']],'gap',z@g,'repeat',z@(S0['repeat']-O['repeat']))
for k in ['count','latecount']:
 for a in E:
  z=T[a]['redo'+k]*T[a]['swap'+k];v=arr(E,7)[a];print('both used',a,k,sum(z),'answer changed',sum(z*(v['redo'+k]!=v['swap'+k])))
