import json,hashlib,collections,itertools
from pathlib import Path as P
A=P('audit23'); E=P('evidence/goal/experiment'); J=lambda p:json.loads(p.read_text()); H=lambda x:hashlib.sha256(x).hexdigest()
sha={f:h for h,f in (l.split() for l in (A/'models.sha256').read_text().splitlines())}
assert len(sha)==18
base='/home/grporun/goal/experiment/'
for m,r in [('checkpoints/sft_merged',E/'results/selected_sft.json'),('models/goal',E/'results/selected_grpo.json'),('models/old',P('orig23/results/selected_grpo.json')),('models/archive_sft',P('orig23/results/selected_sft.json')),('models/direct',P('orig23/results/selected_ablation.json'))]:
    meta=J(A/m/'merge_manifest.json'); sel=J(r)
    assert meta['adapter_sha256']==sel['artifact_sha256'] and sel['step']==meta['selection']['step'] and meta['dtype']=='bfloat16'
    assert not sel['test_used']
    print(m,sel['step'],sel['correct'],meta['base'])
ref=J(A/'references/gsm8k.json')['items'];out={}
for arm in ['goal','old','direct']:
    prefix='models/'+arm+'/'
    assert H((A/prefix/'merge_manifest.json').read_bytes())==sha[prefix+'merge_manifest.json']
    ident=dict(path=base+prefix[:-1],revision=None,files={f[len(prefix):]:h for f,h in sha.items() if f.startswith(prefix)})
    digest=lambda v:H(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
    rows=J(E/'followup'/(arm+'.json')); items=[]
    for r,refi in zip(rows,ref,strict=True):
        assert r['model_sha256']==digest(ident)
        raw=J(E/r['raw_output_path']);item=raw['problem']; gen=raw['generation']; ids=gen['token_ids'];txt=gen['text'].strip()
        assert item['id']==refi['id'] and digest(item['gold'])==refi['gold_sha256'] and r['question_sha256']==refi['question_sha256']
        items.append((int(r['correct']),ids,'=' in txt.splitlines()[0],int(r['n_tokens'])))
    out[arm]=items
    print(arm,'model verified',digest(ident),'unique prefixes',len(set(tuple(v[1][:8]) for v in items)))
print('goal old direct',collections.Counter(''.join(str(v[0]) for v in row) for row in zip(*out.values())))
for k,l in itertools.combinations(out,2):
    for feat in ('8same','eqsame'):
        counts=collections.Counter(((x[1][:8]==y[1][:8] if feat=='8same' else x[2]==y[2]),x[0]-y[0]) for x,y in zip(out[k],out[l]))
        print(k,l,feat,*[counts[b,d] for b in (True,False) for d in (1,0,-1)])
