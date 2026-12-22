from audit23 import *
for a,b in [('goal','old'),('goal','direct'),('old','direct')]:
    res=list(zip(out[a],out[b]))
    print(a,b,'both eq,only A,only B,neither: size,net A')
    for i,j in [(1,1),(1,0),(0,1),(0,0)]:
        sub=[x[0]-y[0] for x,y in res if x[2]==i and y[2]==j]
        print(len(sub),sum(sub))
    print('A longer',sum(x[3]>y[3] for x,y in res),'B longer',sum(x[3]<y[3] for x,y in res))
    print('A or B clipped or unboxed',sum(x['truncated'] or y['truncated'] or not x['has_boxed'] or not y['has_boxed'] for x,y in zip(*[J(E/'followup'/(arm+'.json')) for arm in (a,b)])))
