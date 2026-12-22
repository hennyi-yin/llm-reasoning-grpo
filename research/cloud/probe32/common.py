import json,gzip,hashlib,random,sys,re,numpy as np
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
A=["direct","old","archive_sft","base"];Q=json.load(open("cases.json"));assert hashlib.sha256(Path("cases.json").read_bytes()).hexdigest()=="14ea3665a9c05c763c5685158e21fa77d4022df448e8a085f09aecdb4cff5dbb"
def read(a):
 d={};F=set()
 for j in range(0,480,120):
  z=json.load(gzip.open(f'data22/{a}-{j:03}.json.gz'));assert z['arm']==a;F.add(z['prompts'])
  for x,r in zip(z['rows'],Q[j:j+120],strict=True):
   assert x['id']==r['id'] and int(correctness_reward([x['text']],[r['gold']])[0])==x['score'];d[r['id']]=x
 assert len(d)==480 and len(F)==1;return d,F.pop()
