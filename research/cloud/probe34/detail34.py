from common import *
N=int(sys.argv[1]);T=[np.loadtxt(a+'.tab',int).reshape(24,6,-1).sum(1) for a in A[:N]]
for j,l in enumerate(open('sources.txt')):print(l.split('|')[0],*['/'.join(map(str,a[j,[2,3,1,6,4]])) for a in T])
