from common import *
D={r['id']:r for r in Q};M=json.load(open('meta.json'));d,_=read('direct');s,_=read('old')
for i in sorted(d):
 if i.endswith('_raw') and (not s[i]['score'] or not d[i]['score']) or i.endswith('_flip') and not s[i]['score']:
  x,y,o,*_=M[i];r=s if not s[i]['score'] else d;print(i,'S' if r==s else 'D',x,o,y,'=',D[i]['gold'],r[i]['text'].replace('\boxed','').replace('The final answer is','').replace('\n',' ')[:300])