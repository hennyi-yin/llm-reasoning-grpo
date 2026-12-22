import re,json,collections
Q=json.load(open('corrected.json'));by=collections.defaultdict(dict)
for r in Q:by[r['p']][r['kind']]=r
for p,R in by.items():
 assert len(R)==9
 q=R['none']['question'];f=p//30;n=list(map(int,re.findall(r'\d+',q)))
 if f==0:t,a,b=n;m=t//a;g=sum([t,m,m*2-b])
 if f==1:a,t,b,h=n;m=t//a;g=m*h+(m+b)*h
 if f==2:t,a,b,h,c=n;m=t//a;g=c*(m-b)+h
 if f==3:t,a,h=n;m=t//a;g=t+m-h
 if f==4:h,x,b,y=n;m=x+h;g=x+b*m-y
 if f==5:x,h,a=n;m=x+h;g=(x+a)+(m+a)+(2*m+a)
 if f==6:x,y,a,h,b=n;m=x+y;g=x*(a+h)+y*(a+b)
 if f==7:x,y,a,b,c=n;m=x+y;g=m+a*b-a*c
 if f==8:u,y,h,b,a=n;m=u-y;g=m*h*a+y*b*a
 if f==9:u,h,y,a,b=n;m=u-y;g=m*h-m*a-b
 if f==10:u,y,a=n;m=u-y;g=a*(u+y)
 if f==11:u,y,b,h,l=n;m=u-y;g=m*h-b*h-l
 if f==12:x,a,h,b=n;m=x*a;g=m-b+m-h-b
 if f==13:a,x,h,b=n;m=x*a;g=m*b+(m-h)*b
 if f==14:a,x,h=n;m=x*a;g=5*(m-h)+2*m-h
 if f==15:a,x,h,b=n;m=x*a;g=m*b-h
 if f==16:t,x,b=n;m=t//2-x;g=x*m-b**2
 if f==17:t,h,a=n;m=(t-h)//2;g=3*m-3*a
 if f==18:a,b,t,h=n;m=t*a//(a+b);g=t*b//(a+b)+h-(m-h)
 if f==19:a,x,b,y,t=n;m=a*x+b*y;g=t-a*x-b*y
 for k,r in R.items():
  assert r['mid']==m and int(r['gold'])==(m if k=='sub' else g),(p,n,r,m,g)
  if k not in ['sub','math']:assert r['question'].startswith(q)
print('pass',len(by),len(Q))
