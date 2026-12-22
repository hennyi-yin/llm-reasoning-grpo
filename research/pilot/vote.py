from analyze import a,b,estimate,Counter,csv,json,Path
def by_question(d):
    res={}
    for i,rows in d.items():
        counts=Counter(v['answer'] for v in rows if v['answer']!=None)
        correct={v['answer'] for v in rows if v['reviewed']}
        winners=[x for x in counts if counts[x]==max(counts.values())]
        res[i]=[sum(v['reviewed'] for v in rows),int(bool(winners) and winners[0] in correct),int(len(winners)>1),int(any(x in correct for x in winners)),max([v for x,v in counts.items() if x not in correct]+[0])]
    return res
x,y=map(by_question,[a,b])
with open('votes.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['id']+[m+'_'+k for m in ['base','sft'] for k in ['correct','vote','tie','best_tie','top_wrong']])
    for i in sorted(x):w.writerow([i]+x[i]+y[i])
for d in [x,y]:print([sum(t) for t in zip(*d.values())],Counter(r[4] for r in d.values()))
print(estimate([y[i][1]-x[i][1] for i in x]))
