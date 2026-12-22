import json, statistics as st
from pathlib import Path
for root in [Path('../rerun20/evidence/goal/experiment'),Path('evidence/goal/experiment')]:
 D,O=[json.load(open(root/'followup'/(k+'.json'))) for k in ['direct','old']]
 L=[len(json.load(open(root/i['raw_output_path']))['problem']['question'].split()) for i in D];mid=st.median(L)
 for hi in [False,True]:
  r=[(d,o) for d,o,l in zip(D,O,L) if (l>mid)==hi];print(root,mid,hi,len(r),sum(d['correct'] for d,o in r),sum(o['correct'] for d,o in r),sum(d['correct'] and not o['correct'] for d,o in r),sum(o['correct'] and not d['correct'] for d,o in r))