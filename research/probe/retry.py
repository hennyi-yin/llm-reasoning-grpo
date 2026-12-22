from run import *
for arm in ['base','sft','extra']:
    groups=defaultdict(list)
    for r in csv.DictReader(open(arm+'_answers.csv')):
        groups[r['id']].append((int(r['correct']),bool(r['unused']) and bool(r['answer'])))
    stats=[]
    for i,z in groups.items():
        assert len(z)==8
        # Uniform ordered pair sampled without replacement within each prompt.
        p=sum(c for c,f in z)/8
        q=sum(y if f else c for j,(c,f) in enumerate(z) for k,(y,_) in enumerate(z) if j!=k)/56
        stats.append([i,p,q,q-p,sum(f for c,f in z)/8,z[0][0],z[1][0] if z[0][1] else z[0][0]])
    with open(arm+'_retry.csv','w') as out:
        w=csv.writer(out);w.writerow(['id','baseline','retry','gain','cost_extra','first','first_retry']);w.writerows(stats)
    print(arm,[round(sum(v)/len(v),5) for v in list(zip(*stats))[1:]],ci([s[3] for s in stats]))
