import json,random,re,hashlib
from pathlib import Path
Q={q['id']:q for q in json.load(open('corrected.json'))};rows=[]
for p in range(480):
 f=p//30;r=Q[f'{p}-sub'];story,ask=r['question'].rsplit('. ',1);story+='.'
 parts=story[:-1].split('. ');n=[1,2,1,2,1,2,1,1,2,2,2,2,2,1,1,1][f]
 assert len(parts)>n,(f,parts)
 short='. '.join(parts[:n])+'.';extra=' '.join(parts[n:]);numbers=re.findall(r'\d+',extra)
 placebo=' A separate folder contains '+(' and '.join(v+' notes' for v in numbers) if numbers else 'some notes')+'.'
 main=Q[f'{p}-none'];question=main['question'][len(story)+1:];assert main['question'].startswith(story)
 for k,v in dict(short=short+' '+ask,unrelated=short+placebo+' '+ask,repeat=ask+' '+r['question'],mainrepeat=question+' '+main['question'],control=r['question']).items():
  gold=main['gold'] if k=='mainrepeat' else r['gold'];assert int(gold) not in map(int,re.findall(r'\d+',v))
  rows.append(dict(id=f'{p}-{k}',question=v,gold=gold))
random.Random(2502).shuffle(rows);b=json.dumps(rows).encode();Path('follow.json').write_bytes(b);print(len(rows),hashlib.sha256(b).hexdigest())
