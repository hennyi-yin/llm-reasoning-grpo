from common import *
M=json.load(open('meta32.json'));I=list(M);K='raw repeat sub control role num named math tail step one two join given'.split();X=json.load(open('extra.json'));D={r['id']:r for r in Q+X}
assert hashlib.sha256(Path('extra.json').read_bytes()).hexdigest()=='79a833dfb1a35ddfaa4afa6997492e642eb0106f5e4405e09cd9ad61d8f67cd0'
def load(a):
 d,h=read(a);H=set()
 for j in (0,120):
  z=json.load(gzip.open(f'data22/{a}-{j:03}.extra.meta'));H.add(z['prompts']);assert z['arm']==a
  for x,r in zip(z['rows'],X[j:j+120],strict=True):
   assert x['id']==r['id'] and x['score']==int(correctness_reward([x['text']],[r['gold']])[0]);d[x['id']]=x
 assert len(H)==1 and d.keys()==D.keys();return d,(h,H.pop())
if __name__=='__main__':
 H=set();V={};aN=sys.argv[1]
 for a in A[:int(aN)]:
  d,h=load(a);H.add(h);V[a]={i:x['score'] for i,x in d.items()}
  print(a,'missing',sum(last_boxed(x['text']) is None for x in d.values()),'cut',sum(x['stop']=='length' for x in d.values()))
 assert len(H)==1;print(H);json.dump(V,open('bits'+aN+'.json','w'));s=''.join(str(V[a][i+'_'+k]) for a in V for k in K for i in I);b=int(s,2).to_bytes(len(s)//8,'big');Path('compact'+aN).write_text(b.hex());print(hashlib.sha256(b).hexdigest())
