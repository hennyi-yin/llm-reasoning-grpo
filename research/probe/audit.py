from run import *
cases=json.load(open('../pilot/cases.json'))
with open('audit.csv','w') as out:
    w=csv.writer(out);w.writerow(['id','error','sft','grpo','direct'])
    for r in csv.DictReader(open('../pilot/audit.csv')):
        i=r['id']
        flags=[]
        for m in ['sft','grpo','grpo_no_sft']:
            t=cases[i][m]
            flags.append('|'.join(inspect(t,to_decimal(last_boxed(t)))[1]))
        w.writerow([i,r['first_error_at_main_step600'],*flags])
