from invariance_score import *
from switch import build as build_switch
import hashlib
root=Path('phase2')
assert json.load(open('switch.json'))==build_switch()
assert json.load(open('invariance.json'))==build()
for tag,arms in [('invariance',['main','removed','direct','added']),('bridge',['main','removed','direct','added']),('switch',['plain_main','ask_main','generic_main','plain_direct','ask_direct']),('svamp',['plain_sft','ask_sft','plain_main','ask_main','generic_main','plain_direct','ask_direct']),('fresh',['plain_main','ask_main'])]:
    data=json.load(open(tag+'.json'))
    assert len(data)==dict(invariance=1200,bridge=64,switch=256,svamp=1000,fresh=1201)[tag]
    for arm in arms:
        rows=json.load(open(root/f'{tag}_{arm}.json'))
        assert [r['id'] for r in rows]==[r['ID'] for r in data]
        limit=1024 if tag in ['bridge','invariance'] else 512
        assert all(isinstance(r['text'],str) and 0<r['tokens']<=limit and (not r['cut'] or r['tokens']==limit) for r in rows)
    print(tag,len(data),len(arms))
z={a:measure(build(),json.load(open(root/f'invariance_{a}.json'))) for a in ['main','removed','direct','added']}
out={a:summary(v) for a,v in z.items()}
for a,b in [('main','removed'),('added','direct')]:
    x,y=z[a],z[b]
    out[a+'-'+b]=compare(x[:,0]-x[:,1],y[:,0]-y[:,1])
assert out==json.load(open(root/'invariance_summary.json'))
print('Verified paired scores')
