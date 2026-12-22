"""Generate five versions of each controlled word problem."""
import random,json,sys
from pathlib import Path
from collections import Counter
def build():
    rng=random.Random(1213)
    rows=[]; seen=set()
    for j in range(240):
        who,where,item,unit=[('Mia','a bakery','rolls','trays'),('Leo','a bookstore','books','boxes'),('Ana','a flower shop','roses','baskets'),('Sam','a workshop','bolts','bags'),('Lily','a market','apples','crates'),('Ben','a school','pencils','packs')][j%6]
        op=['add','subtract','multiply','divide'][j//60]
        z=rng.sample(range(11,39),5)
        a,b,x,y,c=z
        if op=='subtract':a+=40
        if op in ('multiply','divide'):
            b=rng.randrange(3,10)
            if op=='divide':a*=b
        while (who,op,a,b) in seen:
            a+=b if op=='divide' else 1
        seen.add((who,op,a,b))
        if op=='add':
            f=[f'{who} had {a} {item}.',f'{who} received {b} more {item}.']
            ask=f'How many {item} does {who} have now?'
            ans=a+b
        if op=='subtract':
            f=[f'{who} had {a} {item}.',f'{who} gave away {b} {item}.']
            ask=f'How many {item} does {who} have left?'
            ans=a-b
        if op=='multiply':
            f=[f'{who} filled {b} {unit}.',f'Each of these {unit} held {a} {item}.']
            ask=f'How many {item} did {who} put in these {unit} in total?'
            ans=a*b
        if op=='divide':
            f=[f'{who} had {a} {item}.',f'{who} split the {item} equally among {b} {unit}.']
            ask=f'How many {item} went into each of those {unit}?'
            ans=a//b
        if x==ans:x=c
        if y==ans:y=c
        assert x!=y and ans not in (x,y)
        pos=(j//6+j)%3
        def question(val,change):
            facts=f.copy()
            if val is not None:facts.insert(pos,f'The store next door has {val} chairs.')
            return ' '.join([f'{who} works at {where}.',*facts,'How many chairs does the store next door have?' if change else ask])
        for name,value,change in [('clean',None,False),('x',x,False),('y',y,False),('ask_x',x,True),('ask_y',y,True)]:
            rows.append(dict(ID=f'{j}-{name}',Body='',Question=question(value,change),Answer=value if change else ans,op=op,position=pos))
    assert len(set(r['Question'] for r in rows))==len(rows)
    return rows
if __name__=='__main__':
    rows=build()
    Path('invariance.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),rows[0],Counter(x['op'] for x in rows))
