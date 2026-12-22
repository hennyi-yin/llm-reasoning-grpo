from collections import Counter,defaultdict
from statistics import mean
from src.extract import numeric_equal,last_boxed,to_decimal
from src.followup_answers import final_candidate
from pathlib import Path
from random import Random
import json,csv,hashlib
reviews=json.load(open("review.json"))

def read(arm):
    d=defaultdict(list)
    for path in sorted(Path('.').glob(arm+'_vllm.json')):
        for row in json.loads(path.read_text()):
            txt=row['text']
            candidate,source=final_candidate(txt,numeric=True)
            key=hashlib.sha256(txt.encode()).hexdigest()
            if source=='review' and not row['cut']:assert key in reviews,key
            reviewed=reviews.get(key,candidate)
            d[row['id']].append(dict(strict=numeric_equal(last_boxed(txt),row['gold']),
              reviewed=numeric_equal(reviewed,row["gold"]),shared=numeric_equal(candidate,row['gold']),answer=to_decimal(reviewed),
              review=source=='review',cut=row['cut'],length=row['tokens']))
    assert all(len(v)==8 for v in d.values())
    return d

def bucket(n):return 0 if n==0 else 2 if n==8 else 1
def estimate(values):
    rng=Random(1213)
    n=len(values)
    b=sorted(sum(rng.choices(values,k=n))/n for _ in range(10000))
    return [round(100*v,2) for v in (mean(values),b[249],b[9749])]

def summarize(a,b,metric):
    matrix=[[0]*3 for _ in range(3)]
    scores=[]
    for i in sorted(a):
        x,y=([int(v[metric]) for v in d[i]] for d in (a,b))
        m,n=sum(x),sum(y)
        matrix[bucket(m)][bucket(n)]+=1
        scores.append((i,m,n, sum(x[:4]),sum(x[4:]),sum(y[:4]),sum(y[4:])))
    with open(metric+'.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['id','base','sft','base_a','base_b','sft_a','sft_b'])
        w.writerows(scores)
    summary={'matrix':matrix}
    for name,fn in [('sample',lambda n:n/8),('pass8',lambda n:int(n>0)),('mixed',lambda n:int(0<n<8)),('perfect',lambda n:int(n==8))]:
        x,y=([fn(r[j]) for r in scores] for j in (1,2))
        summary[name]=[mean(x),mean(y),estimate([s-t for s,t in zip(y,x)])]
    # Both directions between halves for each question, no independent-pair assumption.
    summary['four_to_zero']={key:sum(int(row[j]==4 and row[k]==0) for row in scores for j,k in pairs)
        for key,pairs in dict(base_base=[(3,4),(4,3)],base_sft=[(3,6),(4,5)],
                              sft_sft=[(5,6),(6,5)],sft_base=[(5,4),(6,3)]).items()}
    return summary

a,b=read('base'),read('sft')
out={}
for arm,d in [('base',a),('sft',b)]:
    rows=sum(d.values(),[])
    if rows:
        out[arm]=dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in rows[0] if k!='answer'})
if len(a)==len(b)==64:
    assert a.keys()==b.keys()
    for metric in ['strict','shared','reviewed']:out[metric]=summarize(a,b,metric)
    Path('summary.json').write_text(json.dumps(out,indent=2))
print(out)
