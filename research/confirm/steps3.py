from score import *
from collections import Counter
import re
root=Path('phase2')
rows=list(csv.DictReader(open('gcp-results/svamp_patterns.csv')))
q=json.load(open('svamp.json'))
idx=[i for i,r in enumerate(rows) if r['extra']=='1' and r['missing']=='0' and r['ops']=='1']
assert len(idx)==434
out={}
def result(t,g):
    ok=numeric_equal(to_decimal(last_boxed(t)),g)
    eq=re.findall(r'=\s*\$?\s*(-?\d+(?:\.\d+)?)(?![\d/]|\.\d)',t.replace(',',''))
    return [int(ok),int(len(eq)>=2),int(not ok and any(numeric_equal(n,g) for n in eq)),int(not ok and len(eq)>=2)]
for a in ['plain_main','ask_main','generic_main','plain_direct','ask_direct']:
    p=root/f'svamp_{a}.json'
    if not p.exists():continue
    z=json.load(open(p))
    assert [t['id'] for t in z]==[r['ID'] for r in q]
    m=np.array([result(z[i]['text'],q[i]['Answer']) for i in idx])
    out[a]=dict(counts=m.sum(0).tolist(),single=int(sum((1-m[:,1])*m[:,0])))
    if a=='plain_main':base=m
    else:
        win=(m[:,0]>base[:,0])
        out[a].update(wins=int(sum(win)),multi_to_single_win=int(sum(win&(base[:,1]==1)&(m[:,1]==0))),multi_change=compare(m[:,1],base[:,1]))
print(out)
(root/'steps.json').write_text(json.dumps(out,indent=2))
