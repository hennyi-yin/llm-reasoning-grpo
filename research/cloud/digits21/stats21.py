import json,statistics as st,glob,csv
m=[json.loads(x) for x in open('logs/grpo/metrics.jsonl') if 'grad_norm' in x];print(len(m),m[-1]['step']);
for k in ('reward','grad_norm','frac_reward_zero_std','entropy','completions/clipped_ratio','completions/mean_length'):
 v=[r[k] for r in m];print(k,min(v),max(v),st.mean(v))
for r in m:
 if r['reward'] or r['grad_norm']:print(*[round(r[k],7) for k in ['step','reward','rewards/correctness_reward/mean','rewards/format_reward/mean','grad_norm','frac_reward_zero_std']])
for f in glob.glob('results/dev/grpo/*.csv'):
 r=list(csv.DictReader(open(f)));print(f,len(r),*[sum(i[k]=='True' for i in r) for k in ('correct','has_boxed','truncated')])