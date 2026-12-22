import csv,json,hashlib,statistics as st
from pathlib import Path as P
from collections import Counter
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=None; vals={}
for name,base,phase in [('orig_sft','orig23','sft'),('orig_grpo','orig23','grpo'),('direct','orig23','ablation'),('mask_sft','evidence/goal/experiment','sft'),('mask_grpo','evidence/goal/experiment','grpo')]:
    b=P(base); sel=json.loads((b/f'results/selected_{phase}.json').read_text()); path=b/sel['raw_predictions']
    assert H(path)==sel['raw_predictions_sha256']
    res=[];keys=[]
    for r in csv.DictReader(path.open()):
        p=b/r['raw_output_path']; assert H(p)==r['raw_output_sha256']
        j=json.loads(p.read_text()); keys.append((j['problem'],r['protocol_sha256']))
        ids=j['generation']['token_ids']; first=j['generation']['text'].strip().splitlines()[0]
        res.append((ids,int(r['correct']=='True'),'=' in first,int(r['n_tokens'])))
    if not ref:ref=keys
    assert keys==ref and len(res)==500 and sum(x[1] for x in res)==sel['correct']
    vals[name]=res; print(name,sum(x[1] for x in res),sum(x[2] for x in res),st.mean(x[3] for x in res))
for a,b in [('orig_sft','orig_grpo'),('mask_sft','mask_grpo'),('orig_grpo','mask_grpo'),('mask_grpo','direct'),('orig_grpo','direct')]:
    pairs=list(zip(vals[a],vals[b])); print(a,b)
    for k in [1,8,16]:
        m=Counter((x[0][:k]==y[0][:k],y[1]-x[1]) for x,y in pairs)
        print(k,*[m[eq,v] for eq in [True,False] for v in [1,0,-1]])
