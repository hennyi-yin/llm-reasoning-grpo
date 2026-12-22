from pathlib import Path
import re
v=Path('verify.py').read_text()
v=v.replace('   rows[x',r'''   if v is None and x['stop']=='stop':
    last=x['text'].strip().splitlines()[-1]
    ns=re.findall(r'(?<![\d.])-?\d+(?:\.\d+)?',last)
    if len(ns)==1 and '=' not in last:w=to_decimal(ns[0])
   if not x['score'] and r['kind']=='pair' and arm!='base':print(arm,r['id'],r['question'],r['gold'],repr(x['text']),file=errors)
   rows[x''')
with open('errors24.txt','w') as errors:exec(v.replace('paired.json','secondary.json'))
