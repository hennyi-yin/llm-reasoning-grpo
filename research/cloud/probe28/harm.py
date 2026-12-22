from stats28 import *
for a in M:
 d,_=read(a);T=M[a];Y=[]
 for j,(i,q,g,e,f,src) in enumerate(L):
  x=d[i+'-expr'];s=x['text'];v=to_decimal(last_boxed(s));z=to_decimal(str(__import__('ast').literal_eval(e.split()[0])));op=e.split()[1];y=to_decimal(e.split()[2]);val={'+':lambda:z+y,'-':lambda:z-y,'*':lambda:z*y,'/':lambda:z/y}[op]()
  if T[j,3] and not T[j,4]:
   Y.append([int(v==val),int(v==None),int(x['stop']=='length')]);print(a,j,i,e,f,g,str(v),int(v==val),s[:160].replace(chr(10),' '))
 print('SUM',a,len(Y),np.sum(Y,0),sum((T[:,3]==0)&(T[:,4]==1)))
