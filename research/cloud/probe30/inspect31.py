from common import *
R=json.load(open('trace.json'));B=json.load(open('blind31.json'))
for j in map(int,sys.argv[1:]):
 k,i,g,a,*_=B[j];v=next(v for v in R if v[:3]==[k,a,i]);print(j,g,v[-2][-100:],v[-1].replace('\n',' ')[-134:])