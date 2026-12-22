import json,gzip,hashlib,random,sys,re,numpy as np
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
A=["direct","old","archive_sft","base"];Q=json.load(open("cases.json"));assert hashlib.sha256(Path("cases.json").read_bytes()).hexdigest()=="8c7717533ce5cc8831c89c0be775bffcddb6fd33e1165824f803169b470ba3e3"
def read(a):
 d={};F=set()
 for j in range(0,1440,120):
  z=json.load(gzip.open(f'data22/{a}-{j:03}.json.gz'));assert z['arm']==a;F.add(z['prompts'])
  for x,r in zip(z['rows'],Q[j:j+120],strict=True):
   assert x['id']==r['id'] and int(correctness_reward([x['text']],[r['gold']])[0])==x['score'];d[r['id']]=x
 assert len(d)==1440 and len(F)==1;return d,F.pop()
