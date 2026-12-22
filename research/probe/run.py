import sys,re,csv,json,hashlib,math,random
from decimal import Decimal
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,'../pilot')
from src.extract import numeric_equal,to_decimal,last_boxed
from src.followup_answers import final_candidate
num=re.compile(r'\d+(?:\.\d+)?')
rhs=re.compile(r'=[ \t]*([+-]?\d+(?:\.\d+)?)(?![\d.]|\s*[*+/×÷^]|\s*-\s*\d)')
def inspect(text,ans):
    s=re.sub(r'(?<=\d),(?=\d{3}\b)','',text.replace('\\$', '').replace('$','').replace('−','-'))
    s=re.sub(r'(?<=\d)\.(?!\d)',' ',s)
    hits=list(rhs.finditer(s))
    end={Decimal(m[0]):m.start() for m in num.finditer(s)}
    unused=[m[1] for m in hits if Decimal(m[1])!=ans and end.get(abs(Decimal(m[1])),-1)<m.end()]
    return len(hits),unused
def choose(rows):
    ok=[v for v,flag in rows if v!=None]
    keep=[v for v,flag in rows if v!=None and not flag]
    top=lambda a:Counter(a).most_common(1)[0][0] if a else None
    return top(ok),top(keep or ok)
def ci(ds):
    rng=random.Random(1213)
    n=len(ds)
    d=sorted(sum(rng.choices(ds,k=n))/n for _ in range(10000))
    return [round(100*v,2) for v in [sum(ds)/n,d[249],d[9749]]]
def tab(data):
    groups=Counter((flag,correct) for flag,correct,k in data)
    return [[groups[f,1],groups[f,0]] for f in [True,False]]
def samples(label,path,mode):
    data=json.load(open(path))
    groups=defaultdict(list)
    rev=json.load(open('../pilot/review.json')) if mode=='review' else {}
    detail=[]
    for r in data:
        text=r['text']
        v=last_boxed(text) if mode=='strict' else rev.get(hashlib.sha256(text.encode()).hexdigest(),final_candidate(text,numeric=True)[0])
        v=to_decimal(v)
        k,u=inspect(text,v)
        groups[r['id']].append((v,bool(u),r['gold']))
        detail.append([r['id'],v,k,','.join(u),int(numeric_equal(v,r['gold'])),r['cut']])
    assert all(len(z)==8 and len(set(g for _,_,g in z))==1 for z in groups.values())
    votes=[]
    for i,z in groups.items():
        a,b=choose([(v,f) for v,f,g in z])
        g=z[0][2]
        votes.append([i,a,b,int(numeric_equal(a,g)),int(numeric_equal(b,g)),sum(f for _,f,_ in z)])
    for name,head,rows in [('answers','id,answer,equalities,unused,correct,cut',detail),('votes','id,plurality,filtered,old_correct,new_correct,flagged',votes)]:
        with open(label+'_'+name+'.csv','w') as out:
            w=csv.writer(out);w.writerow(head.split(','));w.writerows(rows)
    diff=[r[4]-r[3] for r in votes]
    valid=[(bool(u),c,k) for i,v,k,u,c,t in detail if v!=None and not t]
    return dict(n=len(votes),old=sum(r[3] for r in votes),new=sum(r[4] for r in votes),changed=sum(r[1]!=r[2] for r in votes),won=diff.count(1),lost=diff.count(-1),delta_ci=ci(diff),table=tab(valid),unscored=len(detail)-len(valid))
def test():
    d=defaultdict(list)
    with open('test.csv','w') as out:
        w=csv.writer(out);w.writerow(['arm','id','strict','tokens','cut','answer','equalities','unused'])
        for arm,i,c,t,l,text in json.load(open('test.json')):
            v=to_decimal(last_boxed(text))
            k,u=inspect(text,v)
            w.writerow([arm,i,c,l,t,v,k,','.join(u)])
            if v!=None and not t:d[arm].append((bool(u),c,k))
    return {arm:dict(all=tab(rows),multi=tab([r for r in rows if r[2]>=2])) for arm,rows in d.items()}
if __name__=='__main__':
    assert inspect('3+5=8. 5+3=8. 2+4=6.',6)==(3,['8'])
    assert inspect('3+5=8. 8+3=11.',11)==(2,[])
    assert choose([(1,True),(2,False)])==(1,2)
    result={}
    if Path('test.json').exists():result['test']=test()
    for arm in ['base','sft']:
        result[arm]=samples(arm,'../pilot/'+arm+'_vllm.json','review')
    if Path('sft_vllm.json').exists():
        result['extra']=samples('extra','sft_vllm.json','strict')
        assert result['extra']['n']==436
    print(result)
    Path('results.json').write_text(json.dumps(result,indent=2))
