from pathlib import Path
import json,statistics as st
root=Path(__file__).resolve().parent
old=root/'interrupted/restore/logs'
new=root/'evidence/goal/experiment/logs'
assert json.loads((old/'labels23.json').read_text())==json.loads((new/'labels23.json').read_text())
def load(path):
    a=[json.loads(r) for r in path.read_text().splitlines()]
    return {r['step']:r for r in a if 'loss' in r}
a,b=[load(d/'sft/metrics.jsonl') for d in (old,new)]
subset=sorted(set(a)&set(b)&set(range(450,691,10)))
assert subset
for k in ('learning_rate','grad_norm','loss','entropy','mean_token_accuracy'):
    dif=[abs(float(a[s][k])-float(b[s][k])) for s in subset]
    print(k,len(dif),max(dif),st.mean(dif))
x={a[i]['num_tokens']-b[i]['num_tokens'] for i in subset}
print('cumulative token offsets',sorted(x))
steps=[json.loads(r)['step'] for r in (new/'sft/step_times.jsonl').read_text().splitlines()]
assert steps==list(range(1,1+len(steps)))
print('unique SFT steps',len(steps))
