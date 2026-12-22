import csv,json
from pathlib import Path
from collections import Counter
dev=Path('../repo/results/dev')
def read(folder,step):
    with open(dev/folder/f'checkpoint-{step}.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==500
    scores={int(r['id'].split('-')[1]):int(r['correct']=='True') for r in rows}
    assert sorted(scores)==json.load(open('split.json'))['dev']
    return scores
s=read('sft',436)
stages=[read(folder,k) for folder in ['grpo','grpo_no_sft'] for k in range(50,601,50)]
with open('trajectory.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['id','sft','sft_grpo_50_to_600','direct_50_to_600','n_main','n_direct'])
    for i in sorted(s):
        z=[str(d[i]) for d in stages]
        w.writerow([i,s[i],''.join(z[:12]),''.join(z[12:]),z[:12].count('1'),z[12:].count('1')])
for group in (0,1):
    ids=[i for i in s if s[i]==group]
    print('SFT',group,len(ids))
    for start in [0,12]:
        print([sum(d[i] for i in ids) for d in stages[start:start+12]])
        print(Counter(sum(d[i] for d in stages[start:start+12]) for i in ids))
print('paired by step',[(k*50+50,sum(stages[k+12][i]-stages[k][i] for i in s)) for k in range(12)])
