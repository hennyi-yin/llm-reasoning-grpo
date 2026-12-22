for a,b in [('direct','old'),('base','archive_sft')]:
 print(a,b)
 diff={k:Z[a,k]-Z[b,k] for k in kinds}
 for k in kinds:
  print(k,'both,relax,acc',*[ci(x) for x in diff[k][:,:3].T]);print('by family',diff[k][:,0].reshape(6,40).sum(1))
 for k in kinds[1:]:
  print('interaction',k,*[ci(x) for x in (diff['pair']-diff[k])[:,:3].T])
 for m in [a,b]:
  x,y,z=[Z[m,k][:,0] for k in kinds];print(m,'both controls pass, pair fails',int(((x==0)&(y==1)&(z==1)).sum()),'out of',int((y*z).sum()),'pair by template',x.reshape(6,40).sum(1))
