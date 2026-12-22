from run import *
def paired(arm):
    d=defaultdict(list)
    for r in csv.DictReader(open(arm+'_answers.csv')):
        if r['answer'] and r['cut']=='False':
            d[r['id']].append((bool(r['unused']),int(r['correct']),int(r['equalities'])))
    gaps=[]
    for rows in d.values():
        hit,rest=tab(rows)
        if min(sum(hit),sum(rest)):
            gaps.append(rest[0]/sum(rest)-hit[0]/sum(hit))
    v=list(csv.DictReader(open(arm+'_votes.csv')))
    return dict(mixed=len(gaps),gap=ci(gaps),positive=sum(g>0 for g in gaps),negative=sum(g<0 for g in gaps),unchanged_accuracy=sum(g==0 for g in gaps),
        touched=sum(int(r['flagged'])>0 for r in v),fully_filtered=sum(int(r['flagged'])==8 for r in v),
        multi=tab([r for rows in d.values() for r in rows if r[2]>=2]))
def check():
    for arm in ['base','sft']:
        old=list(csv.DictReader(open('../pilot/votes.csv')))
        expected={r['id']:r[arm+'_vote'] for r in old}
        assert {r['id']:r['old_correct'] for r in csv.DictReader(open(arm+'_votes.csv'))}==expected
    if Path('sft_vllm.json').exists():
        q=json.load(open('questions.json'))
        data=json.load(open('sft_vllm.json'))
        assert Counter(str(r['id']) for r in data)==Counter({i:8 for i in q})
        assert all(r['gold']==q[str(r['id'])]['answer'].split('####')[-1].strip() and 0<r['tokens']<=512 for r in data)
        assert set(q).isdisjoint(json.load(open('../pilot/questions.json')))
        assert set(map(int,q))|set(map(int,json.load(open('../pilot/questions.json'))))==set(json.load(open('../pilot/split.json'))['dev'])
    if Path('test.csv').exists():
        rows=list(csv.DictReader(open('test.csv')))
        assert len(set((r['arm'],r['id']) for r in rows))==6595
        print(Counter(r['arm'] for r in rows if r['strict']=='1'))
check()
results={arm:paired(arm) for arm in ['base','sft','extra'] if Path(arm+'_votes.csv').exists()}
print(results)
Path('paired.json').write_text(json.dumps(results,indent=2))
