import sys,json
from pathlib import Path
sys.path.insert(0,'../pilot')
from src.extract import numeric_equal,last_boxed
for ds in ['fresh','svamp']:
 data=json.load(open(ds+'.json'))
 for m in ['main','removed','direct','added']:
    p=Path('gcp-results')/(ds+'_'+m+'.json')
    if not p.exists():continue
    rows=json.load(open(p))
    print(ds,m,len(rows),[sum(numeric_equal(last_boxed((r['short'] if short else None) or r['text']),d['Answer']) for r,d in zip(rows,data,strict=True)) for short in [True,False]],round(sum(r['tokens'] for r in rows)/len(rows)))
