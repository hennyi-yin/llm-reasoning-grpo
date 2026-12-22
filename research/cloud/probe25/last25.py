from pathlib import Path
import json,gzip,sys,re
from judge.src.extract import last_boxed,to_decimal
A=sys.argv[1];K=sys.argv[2];q={r['id']:r for r in json.load(open('corrected.json'))};d={x['id']:x['text'] for f in Path('data22').glob(A+'-*.gz') for x in json.load(gzip.open(f))['rows']}
for p in map(int,sys.argv[3:]):
 i=f'{p}-{K}';print(i,q[i]['question'],q[i]['gold'],d[i][-510:])
