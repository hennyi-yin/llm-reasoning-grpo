import statistics as st,json
from pathlib import Path
for d,t in [('evidence/goal/experiment/logs/grpo',450),('orig23/logs/grpo',600),('orig23/logs/grpo_no_sft',400)]:
    data=[json.loads(l) for l in open(d+'/metrics.jsonl')];r={x['step']:x for x in data if 'entropy' in x}
    assert sorted(r)==list(range(5,601,5))
    print(d)
    for h in sorted(set([50,t,600])):
        x=[r[i] for i in range(h-45,h+1,5)]
        print(h,*[round(st.mean(v[k] for v in x),4) for k in ('entropy','completions/mean_length','frac_reward_zero_std','rewards/correctness_reward/mean','completions/clipped_ratio')])
