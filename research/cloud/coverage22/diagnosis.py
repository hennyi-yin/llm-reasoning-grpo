from cues import *
from judge.src.extract import to_decimal,last_boxed
steps=np.array([r['answer'].count('<<') for r in refs]);ids85=np.zeros(500,dtype=bool)
from persist import locked,same
ids85[locked]=True
ids37=np.zeros(500,dtype=bool);ids37[same]=True
for b in ['fixed8','fixed1']:
 rows=json.load(open('data22/cue-old-'+b+'.meta'));X['old',b]=rows;C['old',b]=np.array([r['correct'] for r in rows])
for u in [steps<=2,steps==3,steps>=4,ids85,ids37,V]:
 print('SUBSET',u.sum(),[int(k[u].sum()) for k in C.values()],delta((C['old','base']-C['old','none'])[u]))
for i,r in enumerate(refs):
 if not (V[i] and ids85[i] and C['old','base'][i] and not C['old','none'][i] and C['direct','none'][i]):continue
 print('CASE',r['id'],r['gold'],r['question'])
 for k in ['none','base']:
  v=X['old',k][i];print(k,repr(v['prefix']),v['text'][:850])
