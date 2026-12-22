"""Question-paired descriptive contrasts on the published 4-arm GSM8K test ledger only."""
from pathlib import Path
from hashlib import sha256
import csv, json, sys
from collections import Counter
import numpy as np
here = Path(__file__).resolve().parent
repo = here.parents[1]/'repo'
sys.path.insert(0,str(repo))
from src.extract import numeric_equal, last_boxed
from src.followup_answers import final_candidate
models=('base','sft','ablation','grpo')
manual=json.loads((repo/'results/followup/gsm8k/manual_answers.json').read_text())
used=set(); queue={}; data={}; problems={}; protocols=set(); reviewed=[]; lengths={}; prefixes={}; eq={}
for r in csv.DictReader((repo/'results/per_problem.csv').open(encoding='utf8')):
    m=r['model']
    if m not in models or r['task']!='gsm8k':continue
    i=r['id']
    assert r['split']=='test' and (i,m) not in data
    raw=(repo/r['raw_output_path']).read_bytes()
    if sha256(raw).hexdigest()!=r['raw_output_sha256']:raw=raw.replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==r['raw_output_sha256']
    a=json.loads(raw); p=a['problem']; x=a['generation']['text']
    assert p==problems.setdefault(i,p) and p['id']==i and a['identity']['model']==m
    assert sha256(p['question'].encode()).hexdigest()==r['question_sha256']
    assert r['protocol_sha256']==a['identity']['protocol_sha256']
    protocols.add(r['protocol_sha256'])
    strict=int(r['correct']=='True')
    assert strict==numeric_equal(last_boxed(x),p['gold'])
    v,t=final_candidate(x,numeric=True)
    key=sha256(x.encode()).hexdigest()
    if key in manual:
        used.add(key);v=manual[key]
    elif t=='review':
        # Blind inspection of the eight unique completion endings found no definitive answer.
        assert key[:7] in {'fded9c8','1cfc581','f62a5cb','7dd3f24','069dea1','dea13a4','dd71416','79cdd1d'}
        queue[key]=x
        reviewed.append((m,r['truncated'],r['finish_reason']))
        assert v is None
    lengths[i,m]=int(r['n_tokens'])
    prefixes[i,m]=a['generation']['token_ids'][:8]
    eq[i,m]='=' in x.strip().splitlines()[0]
    data[i,m]=(strict,int(numeric_equal(v,p['gold'])),int(t=='review' and key not in manual))
assert len(protocols)==1 and len(data)==1319*4 and used==set(manual)
print('original manual keys',len(used),'additional unique no-final',len(queue),Counter(reviewed))
(here/'pending.json').write_text(json.dumps(queue,indent=2,ensure_ascii=False))
A=np.array([[data[f'test-{i}',m] for i in range(1319)] for m in models])
print('strict, flexible, additional no-final',A.sum(axis=1))
assert list(A[:,:,1].sum(axis=1))==[977,787,981,843]
assert list(A[:,0:1319,0].sum(axis=1))==[910,787,981,843]
assert list(A[[0,2],:,1].sum(axis=1))==[977,981]
def contrast(x):
    values,cnts=np.unique(x,return_counts=True)
    draws=np.random.default_rng(0).multinomial(len(x),cnts/len(x),10000)
    return np.round(100*np.r_[x.mean(),np.quantile(draws@values/len(x),[.025,.975])],3).tolist()
for col in [0,1]:
    b,s,d,g=A[:,:,col]
    print('strict' if col==0 else 'followup')
    for name,x in [('base-sft',b-s),('direct-staged',d-g),('direct-base',d-b),('staged-sft',g-s),('gap change',(d-g)-(b-s))]:
        print(name,contrast(x))
    for u,v in [(1,0),(0,1),(1,1),(0,0)]:
        mask=(b==u)&(s==v)
        print('B S n direct staged net',u,v,mask.sum(),d[mask].sum(),g[mask].sum(),(d-g)[mask].sum())

for m in models:
    print(m,'eq on first line',sum(eq[f'test-{i}',m] for i in range(1319)))
for m,n in [('base','sft'),('base','ablation'),('sft','grpo'),('ablation','grpo')]:
    print('first8 match',m,n,sum(prefixes[f'test-{i}',m]==prefixes[f'test-{i}',n] for i in range(1319)))
    print('first longer',sum(lengths[f'test-{i}',m]>lengths[f'test-{i}',n] for i in range(1319)))
    print('first correct only / second correct only',Counter((a,b) for a,b in zip(A[models.index(m),:,1].tolist(), A[models.index(n),:,1].tolist())))
