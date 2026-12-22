from check32 import *
a,k=sys.argv[1:3];d,_=load(a)
for i in sys.argv[3:]:
 x=d[i+'_'+k];s=x['text'].replace('\n',' ');print(i,D[i+'_'+k]['gold'],s if len(s)<320 else s[:150]+' ... '+s[-135:])
