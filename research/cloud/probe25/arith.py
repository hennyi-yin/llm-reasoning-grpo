exec(open('rhs.py').read().split('for a in sys.argv')[0])
from fractions import Fraction
import ast,operator
def calc(n):
 if isinstance(n,ast.Constant) and type(n.value)==int:return Fraction(n.value)
 return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(n.op)](calc(n.left),calc(n.right))
def equations(s):
 s=s.split('\\boxed')[0].replace('\\times','*').replace('\\cdot','*').replace('\\div','/').replace('×','*').replace('÷','/').replace('$','').replace('−','-').replace('\\,','').replace('\\(','').replace('\\)','').replace('\\[','').replace('\\]','')
 s=re.sub(r'(?<=\d)\s*x\s*(?=\d)','*',s);s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 for line in s.splitlines():
  line=re.sub(r'^\s*\d+[.)]\s+','',line).strip()
  match=re.search(r'(?:^|[:=]\s*|\s+is\s+|\s+of\s+)([\d ()+*/-]{3,80})\s*=\s*(\d+)(?:\s*[.]?$|\s+[a-zA-Z]|\s*\\text)',line)
  if not match:continue
  try:
   e=match[1].strip();t=ast.parse(e,mode='eval').body
   if not isinstance(t,ast.BinOp):continue
   v=calc(t);yield (e,v,int(match[2]))
  except Exception:continue
for a in sys.argv[1:]:
 D={x['id']:x['text'] for f in Path('data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']};assert len(D)==5400
 for k in ('none','math'):
  T=[];fix=[]
  for p in range(600):
   i=f'{p}-{k}';g=int(Q[i]['gold']);s=D[i];w=to_decimal(last_boxed(s));z=list(equations(s));bad=any(b!=c for _,b,c in z)
   late=z and z[-1][2]==w and w!=z[-1][1] and z[-1][1].denominator==1
   if late and z[-1][1]==g:fix.append((p,z[-1][0],g,int(w)))
   T.append([bool(z),bad,bad and w!=g,bool(late),bool(late and w==g),bool(late and z[-1][1]==g)])
  print(a,k,np.sum(T,0),fix[:4]);print(np.array(T).reshape(20,30,6).sum(1)[:,2].tolist())
