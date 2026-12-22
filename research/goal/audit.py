from pathlib import Path
import sys,json,hashlib,statistics
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from target import goal_line
sys.path.insert(0,str(Path('../repo').resolve()))
from src.train_sft import to_sft
from src.train_grpo import to_rl
from src.data import load_split
from src.protocol import require_memory_decision
from src.training import assert_grpo_pair
from src.common import load_config
decision=require_memory_decision()
assert_grpo_pair()
cache=Path.home()/'.cache/huggingface/hub'
tok=AutoTokenizer.from_pretrained(cache/('models--'+decision['model_id'].replace('/','--'))/'snapshots'/decision['revision'],local_files_only=True)
cfg=load_config('configs/data.yaml')['gsm8k']
data=pq.read_table(cache/('datasets--'+cfg['repo'].replace('/','--'))/'snapshots'/cfg['revision']/cfg['files']['train']).to_pylist()
ids=load_split()['train']
old,new,goals=[],[],[]
digest=hashlib.sha256()
for i in ids:
    r=data[i]
    base=to_sft(r)
    assert base['prompt']==to_rl(r)['prompt']
    g=goal_line(r['question'])
    assert g.removeprefix('The question asks "').removesuffix('"\n') in r['question']
    goals.append(g)
    m=base['prompt']+base['completion']
    old.append(tok.apply_chat_template(m,tokenize=False))
    m[-1]['content']=g+m[-1]['content']
    digest.update((json.dumps(m,ensure_ascii=False,sort_keys=True)+'\n').encode())
    new.append(tok.apply_chat_template(m,tokenize=False))
def lengths(a):return list(map(len,tok(a,add_special_tokens=False,verbose=False)['input_ids']))
x,y=lengths(old),lengths(new)
print('longest goal',max(goals,key=len)[:400], 'shortest',min(goals,key=len))
out=dict(n=len(ids),sha256=digest.hexdigest(),max_before=max(x),max_after=max(y),truncated_before=sum(a>1024 for a in x),truncated_after=sum(a>1024 for a in y),mean_added=statistics.mean(b-a for a,b in zip(x,y)),nonquestion=sum(not g.endswith('?"\n') for g in goals))
print(out)
Path('audit.json').write_text(json.dumps(out,indent=2))
Path('goals.json').write_text(json.dumps(goals,indent=1))
assert max(y)<=1024 and len(y)==6973
