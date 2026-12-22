import json,gzip,hashlib,random,sys,re,numpy as np
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
A=['direct','old','base','archive_sft'];K='raw repeat control pair expr unit'.split();L=json.load(open('clean28.json'));Q=json.load(open('cases.json'));assert hashlib.sha256(Path('cases.json').read_bytes()).hexdigest()=='62096594a0d507f48c0dde2e0df100c354dd9f1824f0b3c7252f8a09c43ae968'
def read(a):
 d={};F=set()
 for j in range(0,2700,120):
  z=json.load(gzip.open(f'data22/{a}-{j:03}.json.gz'));assert z['arm']==a;F.add(z['prompts'])
  for x,r in zip(z['rows'],Q[j:j+120],strict=True):
   assert x['id']==r['id'] and int(correctness_reward([x['text']],[r['gold']])[0])==x['score'];d[r['id']]=x
 assert len(d)==2700 and len(F)==1;return d,F.pop()
if __name__=='__main__':
 T={};F=set();B=[]
 for a in A[:int(sys.argv[1])]:
  d,h=read(a);F.add(h);T[a]=[[d[i+'-'+k]['score'] for k in K] for i,*_ in L]
  if a in A[:2]:
   for j,(i,q,g,e,f,src) in enumerate(L):
    x=d[i+'-raw']
    if not x['score']:B.append([a,j,q,f,g,x['text']])
 assert len(F)==1;random.Random(2801).shuffle(B);json.dump(B,open('blind.json','w'));json.dump(T,open('scores.json','w'));print(len(B),F)
