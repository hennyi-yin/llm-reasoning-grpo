import re,json,decimal,collections as c,pathlib as p
E=p.Path('evidence/goal/experiment'); read=lambda f:json.loads((E/f).read_text())
num=r'(?<![0-9.])[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![0-9]|\.[0-9])'
val=lambda s:decimal.Decimal(s.replace(',',''))
for arm in ('goal','old','direct'):
    cnt=c.Counter(); ids=[]
    for r in read('followup/'+arm+'.json'):
        x=read(r['raw_output_path']); g=x['problem']['gold']; txt=x['generation']['text']; q=x['problem']['question']
        if r['correct']:continue
        cnt['wrong']+=1
        if not re.fullmatch(num,g):continue
        if val(g) in [val(a) for a in re.findall(num,q)]:continue
        cnt['eligible']+=1
        prefix=txt.rsplit('\\boxed',1)[0]; rhs=re.findall(r'=\s*\$?('+num+')',prefix)
        if val(g) in [val(v) for v in rhs]:cnt['hit']+=1;ids.append(r['id'])
    print(arm,cnt,ids[:5])
