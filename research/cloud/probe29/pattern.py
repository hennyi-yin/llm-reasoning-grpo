from common import *
from collections import Counter
from decimal import Decimal
for arm in sys.argv[1:]:
 D,_=read(arm);Y=[]
 for j,(it,a,b,c,r,h) in enumerate(P):
  row=[]
  for k,(n,m) in enumerate([(a,a*b*r),(b,a*b*r),(b,b*b*r),(1,a*b*r)]):
   x=[]
   for w in (0,1):
    key=f'p{j}-{k}{w}';z=D[key];s=z['text'];v=to_decimal(last_boxed(s));gold=(m*c//n if w else m)+h;assert z['score']==(v==gold)
    opt={'correct':gold,'divide+extra':m//n+h,'multiply+extra':m*n+h,'group+extra':m+h,'ignore_scope':m*c+h,'per':m//n,'omit_extra':m*c//n,'add_count':m+n+h,'per_plus_count':m//n+n+h,'count_once':n+h,'scale_extra':(m//n+h)*c,'times_extra':m+n*h,'missing':None};cat=next((cat for cat,t in opt.items() if v==t),'other');x.append(cat)
    if not z['score']:print(arm,j,k,w,it,n,m,c,h,v,cat,' '.join(s.split())[:159])
   row.append(x)
  Y.append(row)
 Y=np.array(Y);print(arm,'multi unchanged',Counter(Y[:,:3,0].ravel()),'multi scale',Counter(Y[:,:3,1].ravel()),'one scale',Counter(Y[:,3,1]))
 print(arm,'equal totals/same goal correct',sum((Y[:,0,0]=='correct')&(Y[:,1,0]=='correct')),'same rate/equal answer',sum((Y[:,0,1]=='correct')&(Y[:,2,1]=='correct')))
