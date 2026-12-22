import csv,hashlib,json,subprocess
from pathlib import Path
repo=Path('../repo')
p=subprocess.Popen(['git','-C',str(repo),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
rows=[]
for r in csv.DictReader(open(repo/'results/per_problem.csv')):
 if r['task']!='gsm8k':continue
 p.stdin.write(('HEAD:'+r['raw_output_path']+'\n').encode());p.stdin.flush()
 n=int(p.stdout.readline().split()[2])
 raw=p.stdout.read(n)
 assert p.stdout.read(1)==b'\n' and hashlib.sha256(raw).hexdigest()==r['raw_output_sha256']
 d=json.loads(raw)
 assert d['problem']['id']==r['id']
 rows.append([r['model'],r['id'],int(r['correct']=='True'),int(r['truncated']=='True'),int(r['n_tokens']),d['generation']['text']])
p.stdin.close();assert p.wait()==0 and len(rows)==6595
Path('test.json').write_text(json.dumps(rows))
