"""Two legitimate computations per story, only the last noun in the question changes."""
import json,random
from pathlib import Path
def build():
    rng=random.Random(1612)
    data=[]
    for i in range(128):
        who=rng.choice(['Mia','Ben','Lily','Ana','Omar','Sam'])
        x,y=rng.sample(['pencils','erasers','cards','pens','books','stickers','markers','notebooks'],2)
        sub=i%2
        rev=(i//2)%2
        while True:
            a,b,c,d=rng.sample(range(11,46),4)
            if sub:a+=40;b+=40
            p,q=(a-c,b-d) if sub else (a+c,b+d)
            if p!=q and {p,q}.isdisjoint({a,b,c,d}):break
        body=f'{who} had {a} {x} and {b} {y}. {who} '+('gave away ' if sub else 'received ')+(f'{d} {y} and {c} {x}.' if rev else f'{c} {x} and {d} {y}.')
        for j,(noun,ans) in enumerate([(x,p),(y,q)]):
            data.append(dict(ID=f'{i}-{j}',Body=body,Question=f'How many {noun} does {who} have now?',Answer=ans,reverse=rev,sub=sub))
    assert len(set(r['Body'] for r in data))==128
    return data
if __name__=='__main__':Path('switch.json').write_text(json.dumps(build(),indent=2))
