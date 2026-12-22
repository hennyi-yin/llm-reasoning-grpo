from pathlib import Path
import json,csv,hashlib,collections
import numpy as np
rng=np.random.default_rng(23)
for step in (436,872):
    data=[]
    for d in ['orig23','evidence/goal/experiment']:
        out=[]
        for r in csv.DictReader(open(f'{d}/results/dev/sft/checkpoint-{step}.csv')):
            raw=(Path(d)/r['raw_output_path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r['raw_output_sha256']
            j=json.loads(raw);t=j['generation'];x=t['text'].strip();ids=t['token_ids']
            assert hashlib.sha256(j['problem']['question'].encode()).hexdigest()==r['question_sha256']
            assert r['split']=='dev' and r['protocol_sha256']==j['identity']['protocol_sha256']=='aee049ead5449ed9d47ad0a9aa550abd40664c76312b78e4d134cee14720f2be'
            assert r['id']==j['problem']['id'] and len(ids)>=8
            out.append((j['problem'],int(r['correct']=='True'),int('=' in x.splitlines()[0]),int(r['n_tokens']),ids))
        assert len(out)==len({v[0]['id'] for v in out})==500
        data.append(out)
        print(step,d,np.mean([v[1:4] for v in out],0))
    a,b=data
    assert all(x[0]==y[0] for x,y in zip(a,b))
    for k in [1,2,3]:
        dif=np.array([y[k]-x[k] for x,y in zip(a,b)])
        boot=np.concatenate([rng.choice(dif,(1000,500)).mean(1) for _ in range(20)])
        print(k,(dif>0).sum(),(dif<0).sum(),dif.mean(),np.quantile(boot,[.025,.975]))
    for k in [1,4,8,16,10000]:
        print(k,sorted(collections.Counter((x[4][:k]==y[4][:k],y[1]-x[1]) for x,y in zip(a,b)).items()))
