from run import *
for arm in ['base','sft','extra']:
    d=defaultdict(list)
    for r in csv.DictReader(open(arm+'_answers.csv')):
        if r['answer']:d[r['id']].append((Decimal(r['answer']),int(r['correct']),bool(r['unused'])))
    stats=Counter()
    for r in csv.DictReader(open(arm+'_votes.csv')):
        z=d[r['id']]
        old=to_decimal(r['plurality'])
        if int(r['old_correct']):continue
        stats['wrong']+=1
        if not any(c for v,c,f in z):continue
        stats['recoverable']+=1
        if any(v==old and f for v,c,f in z):stats['leader_flagged']+=1
        keep=[v for v,c,f in z if c or not f]
        win=Counter(keep).most_common(1)[0][0]
        if any(c and v==win for v,c,f in z):stats['oracle_filter_gain']+=1
    print(arm,stats)
