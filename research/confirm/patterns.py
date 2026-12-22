import csv,json,re
from pathlib import Path
from decimal import Decimal
from collections import Counter
from score import compare,np
root=Path('gcp-results')
def nums(t):
    return set(map(Decimal,re.findall(r'\d+(?:\.\d+)?',t.replace(',',''))))
report={}
for tag in ['fresh','svamp']:
    data=json.load(open(tag+'.json'))
    rows=list(csv.reader(open(root/f'{tag}_recovery.csv')))[1:]
    assert [r[0] for r in rows]==[r['ID'] for r in data]
    out=[]
    for row,q in zip(rows,data):
        i,*rest=row
        c=list(map(int,rest[:6]))
        v=[Decimal(t) if t else None for t in rest[6:]]
        a,b,m,r,d,h=c
        left=[v[0],v[3],v[4]]
        right=[v[1],v[2],v[5]]
        valid=None not in v
        direction=1 if a==r==d==1 and b==m==h==0 else -1 if a==r==d==0 and b==m==h==1 else 0
        stable=direction if valid and len(set(left))==len(set(right))==1 else 0
        x=dict(id=i,valid=int(valid),direction=direction,stable=stable,base=a,sft=b,main=m,removed=r,direct=d,added=h)
        if tag=='svamp':
            raw=nums(q['Body']+' '+q['Question'])
            used=nums(q['Equation'])
            extra=raw-used
            x.update(extra=int(bool(extra)),extra_values='|'.join(map(str,sorted(extra))),missing=int(bool(used-raw)),ops=len(re.findall('[+*/-]',q['Equation'])),kind=q['Type'])
        out.append(x)
    with open(root/f'{tag}_patterns.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    stats=report[tag]={}
    def group(k,rr):
        if not rr:return
        count=lambda col:sum(x[col] for x in rr)
        z=stats[k]=dict(n=len(rr),valid=count('valid'),forward=sum(x['stable']==1 for x in rr),reverse=sum(x['stable']==-1 for x in rr))
        for col in ['base','sft','main','removed','direct','added']:z[col]=count(col)
        z['diff']=compare(np.array([x['direct'] for x in rr]),np.array([x['main'] for x in rr]))['pp']
        print(k,z['n'],z['forward'],z['reverse'],[round(z[c]/z['n']*100,1) for c in ['base','sft','main','removed','direct','added']],z['diff'])
    group(tag,out)
    if tag=='svamp':
        print(Counter((r['missing'],r['ops'],r['extra']) for r in out))
        for e in (0,1):
            sub=[r for r in out if r['extra']==e and not r['missing']]
            group('extra'+str(e),sub)
            group('oneop'+str(e),[r for r in sub if r['ops']==1])
            group('valid_oneop'+str(e),[r for r in sub if r['ops']==1 and r['valid']])
            for t in sorted(set(r['kind'] for r in sub)):
                group(t+str(e),[r for r in sub if r['kind']==t and r['ops']==1])
(root/'patterns.json').write_text(json.dumps(report,indent=2))
