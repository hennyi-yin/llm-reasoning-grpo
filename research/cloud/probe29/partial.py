import json,gzip,hashlib,random,sys,re,numpy as np
from pathlib import Path
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
A=["direct","old","base","archive_sft"];K="raw repeat number unit pad scope alt subraw subunit subpad subscope full null guided plan".split();L,P,R=json.load(open("meta.json"));Q=json.load(open("cases.json"));assert hashlib.sha256(Path("cases.json").read_bytes()).hexdigest()=="a19f5916dc889de89b812c3e0735bc4c0b272295e31aefef194f19425a6018bf"
def read(a):
 d={};F=set()
 for j in range(0,1200 if a=="base" else 2170,120):
  z=json.load(gzip.open(f'data22/{a}-{j:03}.json.gz'));assert z['arm']==a;F.add(z['prompts'])
  for x,r in zip(z['rows'],Q[j:j+120],strict=True):
   assert x['id']==r['id'] and int(correctness_reward([x['text']],[r['gold']])[0])==x['score'];d[r['id']]=x
 assert len(d)==(1200 if a=="base" else 2170) and len(F)==1;return d,F.pop()
