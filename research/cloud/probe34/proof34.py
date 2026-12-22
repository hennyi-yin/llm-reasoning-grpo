from common import *
V=json.load(open('scores'+sys.argv[1]+'.json'));I=sorted(V['direct']);G={x['id']:int(x['gold']) for x in Q};H={x['id']:x['question'] for x in Q}
def eq(s,x,y,z):
 s=re.sub(r'(?<=\d),(?=\d)','',s).replace('−','-');s=re.sub(r'\\text\{[^{}\d]*\}|\$',' ',s)
 for m in re.finditer(r'(?<![.\d])(\d+)[^\d=+*/\-\n]{0,28}([+-])\s*(\d+)[^\d=+*/\-\n]{0,28}=\s*(-?\d+)(?!\d|\.\d)',s):
  b,op,c,j=m.groups();b,c,j=map(int,(b,c,j))
  if {b,c}=={x,y} and j==z and (b+c if op=='+' else b-c)==z:
   return 1+int(all(re.search(r'=\s*'+str(t)+r'(?!\d|\.\d)',s[:m.start()]) for t in (x,y)))
 return 0
K={}
for a,w in V.items():
 d=read(a)[0];L=[]
 for i in I:
  b=i[:-1];x,y=G[b+'0'],G[b+'1'];z=to_decimal(w[i][5]) if w[i][5]!='NA' else None;s=d[i]['text'];h=int(i[-1]);o=int(i[-2]);m=z in (x+y,x-y,y-x);proof=eq(s,x,y,z) if m else 0
  L.append([w[i][0],m,proof>0,proof==2,proof==2 and w[b+'2'][0] and w[b+'3'][0],z in (x,y),z==x+y,z==abs(x-y),z==-abs(x-y)])
 M=np.array(L,int).reshape(24,6,2,5,-1);K[a]=M;np.save(a+'.proof',M);print(a)
 for X in [M[:,:,0,0]+M[:,:,1,1],M[:,:,0,1]+M[:,:,1,0],M[:,:,:,2],M[:,:,:,3],M[:,:,:,4]]:print(*X.reshape(-1,9).sum(0))
if len(K)==4:
 for a,b in [('old','archive_sft'),('direct','base')]:print('shared',a,(K[a][...,:2,3]*K[b][...,:2,3]).sum())
