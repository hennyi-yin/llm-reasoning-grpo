import json
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parents[2]/'repo'
cols=['rewards/correctness_reward/mean','rewards/format_reward/mean','frac_reward_zero_std','entropy','completions/mean_length','completions/clipped_ratio','grad_norm']
print(cols)
for m in ('grpo','grpo_no_sft'):
 rows=[json.loads(l) for l in (root/'logs'/m/'metrics.jsonl').read_text().splitlines()]
 rows=[r for r in rows if 'entropy' in r]
 rows=list({r['step']:r for r in rows}.values())  # use the replay after resuming from step 50
 assert [r['step'] for r in rows]==list(range(5,601,5))
 for a,b in [(0,50),(50,400),(400,600),(0,600)]:
  r=[x for x in rows if a<x['step']<=b]
  print(m,a,b,[round(mean(x[k] for x in r),5) for k in cols])
  print('approx nats per completion', round(mean(x['entropy']*x['completions/mean_length'] for x in r),3))
