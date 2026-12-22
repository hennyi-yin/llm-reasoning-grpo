import json, statistics as s, random
from pathlib import Path
for root in [Path('../rerun20/evidence/goal/experiment'),Path('evidence/goal/experiment')]:
 m=[json.loads(x) for x in open(root/'logs/grpo/metrics.jsonl') if 'frac_reward_zero_std' in x];print(root,len(m),*[round(s.mean(r[k] for r in m),6) for k in ['entropy','completions/mean_length','frac_reward_zero_std','completions/clipped_ratio']]);
 D,O,G=[json.load(open(root/'followup'/(k+'.json'))) for k in ['direct','old','goal']]
 assert all(i['question_sha256']==j['question_sha256'] for i,j in zip(D,O))
 w=sum(i['correct'] and not j['correct'] for i,j in zip(D,O));l=sum(j['correct'] and not i['correct'] for i,j in zip(D,O));random.seed(0);v=sorted(sum(random.choices([1,-1,0],[w,l,1319-w-l],k=1319))*100/1319 for _ in range(10000));print('direct-old',w,l,(w-l)*100/1319,v[249],v[9749]);
 both=[(i,j) for i,j in zip(D,O) if i['has_boxed'] and j['has_boxed'] and not i['truncated'] and not j['truncated']];print('both valid',len(both),sum(i['correct']-j['correct'] for i,j in both))
 print('controls median lengths',s.median(i['n_tokens'] for i in D),s.median(i['n_tokens'] for i in O))