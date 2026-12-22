from dev23 import *
from judge.src.rewards import correctness_reward
arms=['goal','old','direct'];Y={};key=None;pp=set()
for a in arms:
    rows=read('followup/'+a+'.json');assert len(rows)==1319
    prompts=[]; eq=0
    for i,r in enumerate(rows):
        p=r['raw_output_path'];assert H(p)==r['raw_output_sha256']
        v=read(p);item=v['problem'];text=v['generation']['text'];identity=v['identity']
        assert item['id']==r['id']=='test-'+str(i)
        assert all(r[k]==identity[k] for k in ['model','task','split','protocol_sha256','model_sha256'])
        assert r['split']=='test' and r['model']==a and r['task']=='gsm8k'
        pp.add(r['protocol_sha256']);assert hashlib.sha256(item['question'].encode()).hexdigest()==r['question_sha256']
        assert r['correct']==bool(correctness_reward([text],[item['gold']])[0]);prompts.append(item)
        eq+='=' in text.strip().split('\n')[0]
    if key is None:key=prompts
    assert key==prompts and len(pp)==1
    Y[a]=np.array([int(r['correct']) for r in rows]);lens=[r['n_tokens'] for r in rows]
    print(a,Y[a].sum(),Y[a].mean(),eq,st.median(lens),st.mean(lens),sum(r['truncated'] for r in rows),sum(r['has_boxed'] for r in rows))
assert pp=={'aee049ead5449ed9d47ad0a9aa550abd40664c76312b78e4d134cee14720f2be'}
for a,b in [('goal','old'),('goal','direct'),('direct','old')]:
    d=Y[a]-Y[b];B=np.random.default_rng(0).integers(0,len(d),(10000,len(d)))
    print(a,b,int((d>0).sum()),int((d<0).sum()),np.round(100*np.r_[d.mean(),np.quantile(d[B].mean(1),[.025,.975])],3))
