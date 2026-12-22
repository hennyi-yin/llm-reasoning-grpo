from collections import Counter
import json,csv,re
from pathlib import Path
from decimal import Decimal
root=Path('gcp-results')
tab=list(csv.DictReader(open(root/'svamp_patterns.csv')))
gold=json.load(open('svamp.json'))
vals=list(csv.DictReader(open(root/'svamp_recovery.csv')))
result={}
for a in ['main','sft_greedy','added','direct','base_greedy','removed']:
    y=json.load(open(root/f'svamp_{a}.json'))
    stats={k:Counter() for k in ['clean','extra','multi','all']}
    for t,d,v,r in zip(tab,gold,vals,y,strict=True):
        assert t['id']==d['ID']==v['id']==r['id']
        g=Decimal(str(d['Answer']))
        pred=v['value_'+a]
        ok=bool(pred and Decimal(pred)==g)
        text=r.get('short') or r['text']
        rhs=list(map(Decimal,re.findall(r'=\s*\$?\s*(-?\d+(?:\.\d+)?)(?![\d/]|\.\d)',text.replace(',',''))))
        k=('clean' if t['extra']=='0' else 'extra') if t['ops']=='1' and t['missing']=='0' else 'multi'
        for c in [stats[k],stats['all']]:
            c['n']+=1
            c['correct']+=int(ok)
            c['rhs']+=int(bool(rhs))
            c['two']+=int(len(rhs)>=2)
            c['early_gain']+=int(bool(rhs) and rhs[0]==g and not ok)
            c['early_loss']+=int(bool(rhs) and rhs[0]!=g and ok)
            c['any_gain']+=int(g in rhs and not ok)
    result[a]=stats
    print(a,dict(stats['extra']),dict(stats['all']))
(root/'early.json').write_text(json.dumps(result,indent=2))
