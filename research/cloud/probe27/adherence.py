from stats import *
def outputs(a,folder='data22'):
 return {x['id']:x['text'] for f in sorted(Path(folder).glob(a+'-*.gz')) for x in json.load(gzip.open(f))['rows']}
if __name__=='__main__':
 for a in sys.argv[1:]:
  d=outputs(a);print(a,len(d));assert len(d)==7376
  for k in K:
   Y=[]
   for i in S:
    s=d[i+'-'+k].strip();line=s.splitlines()[0] if s else '';h=line.split('=')[0][:160].lower();m=re.search(r'\b(?:find|determine|asked|seeking|want to know|looking for|question asks|quantity|goal|need to know|what is|calculate|figure out)\b',h)
    Y.append([bool(m),'=' not in line,bool(m and '=' not in line)])
   print(k,np.sum(Y,0))
  for j in range(0,500,83):print(S[j],d[S[j]+'-goal'].strip().splitlines()[0][:135])
