import json,hashlib,subprocess,csv,re,random
from pathlib import Path
from decimal import Decimal as F
from collections import Counter
root=Path('../..');repo=root.resolve().parent
qs=list(map(json.loads,open('test.jsonl')))
cache={(a,i):(c,t,l,s) for a,i,c,t,l,s in json.load(open(root/'probe/test.json'))}
assert len(qs)==1319 and len(cache)==6595
arms=['ablation','grpo','sft','base']
D={a:{} for a in arms}
git=subprocess.Popen(['git','-C',str(repo),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
num=r'(?<![.\d])[-+]?\d+(?:\.\d+)?(?!\d|\.\d)'
def nums(s):return [F(v) for v in re.findall(num,s.replace(',',''))]
def sha(b):return hashlib.sha256(b).hexdigest()
for r in csv.DictReader(open(repo/'results/per_problem.csv')):
 a=r['model'];i=r['id']
 if a not in D or r['task']!='gsm8k':continue
 j=int(i.split('-')[1]);q=qs[j]['question'];ref=qs[j]['answer'];g=F(ref.split('####')[-1].strip().replace(',',''))
 assert sha(q.encode())==r['question_sha256']
 git.stdin.write(('HEAD:'+r['raw_output_path']+'\n').encode());git.stdin.flush()
 b=git.stdout.read(int(git.stdout.readline().split()[2]));assert git.stdout.read(1)==b'\n' and sha(b)==r['raw_output_sha256']
 c,t,l,s=cache[a,i];assert s==json.loads(b)['generation']['text'] and c==(r['correct']=='True') and t==(r['truncated']=='True')
 h=re.sub(r'(?<=\d),(?=\d)','',s).replace('−','-');pre=h.split('The final answer is')[0].split('\\boxed')[0]
 eq=[F(v) for v in re.findall(r'=\s*\$?\s*('+num+')',pre)]
 hit=g in nums(h);wide=abs(g) in [abs(v) for v in nums(h)];inp=g in nums(q)
 m=list(dict.fromkeys(v for part in re.findall(r'<<[^<>]+=([^<>]+)>>',ref) for v in nums(part) if v>=2 and v not in nums(q)+[g]));seen=set(nums(pre))
 cat='ok' if c else 'hit' if hit else 'empty' if not m else 'first' if m[0] not in seen else 'later' if set(m)-seen else 'all'
 D[a][j]=dict(id=j,arm=a,correct=c,hit=int(not c and hit),wide=int(not c and wide),eq=int(not c and g in eq),clean=int(not c and g in eq and not inp and not t and r['has_boxed']=='True'),category=cat,cut=t,ref_all=int(set(m)<=seen),gold=str(g))
git.stdin.close();assert git.wait()==0
with open('official31.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(D[arms[0]][0]));w.writeheader()
 for a,T in D.items():
  assert len(T)==1319;w.writerows(T.values());print(a,*[sum(x[k] for x in T.values()) for k in ['correct','hit','wide','eq','clean','cut']])
for a,b in [('ablation','grpo'),('grpo','ablation'),('base','sft'),('sft','base')]:
 L=[i for i in D[a] if D[a][i]['correct'] and not D[b][i]['correct']]
 print(a,b,len(L),Counter(D[b][i]['category'] for i in L),sum(D[b][i]['eq'] for i in L),sum(D[b][i]['clean'] for i in L),sum(D[b][i]['category'] in ('first','later') and D[a][i]['ref_all'] for i in L))
for k in ['hit','wide','eq','clean']:
 d=[D['ablation'][i]['correct']-D['grpo'][i]['correct']-D['grpo'][i][k] for i in range(1319)]
 rng=random.Random(31);b=sorted(sum(rng.choices(d,k=1319))/13.19 for _ in range(10000));print(k,sum(d),round(b[249],2),round(b[9749],2))
