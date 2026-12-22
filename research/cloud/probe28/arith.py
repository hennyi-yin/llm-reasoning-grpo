exec(open('flat.py').read().split('Y={}')[0])
def extract(s):
 s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s);s=re.sub(r'\\times|\\cdot|×|(?<=\d)\s*x\s*(?=\d)','*',s).replace('\\div','/').replace('÷','/');s=re.sub(r'(?<=\d) +[a-zA-Z]+ +(?=[+*/=-])','',s);s=re.sub(r'[ \t$]','',s);s=re.sub(r'\\[\[\]()]','',s)
 for m in re.finditer(r'(?<![.\d+*/(-])(\d+(?:[+*/-]\d+)+)=(-?\d+)(?!\d|\.\d|[-+*/%])',s):
  l,r=m.groups()
  try:x=val(l)
  except Exception:continue
  if x.denominator!=1:continue
  yield int(len(re.findall(r'[-+*/]',l))>1),int(int(r)!=x),m.group()
for dataset in [28,27]:
 Y={}
 for a in A:
  if dataset==28:d=read(a)[0]
  else:d={x['id']:x for f in Path('../probe27/data22').glob(a+'-*.gz') for x in json.load(gzip.open(f))['rows']}
  Y[a]=[]
  for i,r in d.items():
   if not i.endswith('-raw'):continue
   T=list(extract(r['text']));multi=any(k for k,w,e in T);bad=any(k*w for k,w,e in T);single=any((1-k)*w for k,w,e in T);Y[a].append([multi,bad,bad and not r['score'],single,single and not r['score']]);
   if bad:print(dataset,a,i,[(e,r['score']) for k,w,e in T if k*w])
  Y[a]=np.array(Y[a],int);print('SUM',dataset,a,len(Y[a]),Y[a].sum(0))