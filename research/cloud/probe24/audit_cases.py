from pathlib import Path
import json,gzip,numpy as np,sys,hashlib,ast,operator,collections
from judge.src.rewards import correctness_reward
from judge.src.extract import to_decimal,last_boxed
from judge.src.followup_answers import final_candidate
Q=json.load(open('cases.json')); assert len(Q)==len(set(q['id'] for q in Q))==1440
G={r['id']:int(r['gold']) for r in Q}
def value(x):
 if isinstance(x,ast.Constant) and type(x.value)==int:return x.value
 op={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul}[type(x.op)];return op(value(x.left),value(x.right))
for r in Q:assert value(ast.parse(r['expr'],mode='eval').body)==int(r['gold'])
print('cases',len(Q),'unique',len(set(r['question'] for r in Q)))
