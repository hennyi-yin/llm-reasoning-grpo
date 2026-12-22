"""Isolated SFT arm. Route only the completion transformation through the new target."""
import hashlib,json,sys
from pathlib import Path
from src import train_sft
from src.train_grpo import to_rl
from src.goal_target import goal_line
from src.training import training_dataset,assert_grpo_pair,memory_decision
from src.common import load_config
standard=train_sft.to_sft

def transform(row):
    result=standard(row)
    result['completion'][0]['content']=goal_line(row['question'])+result['completion'][0]['content']
    return result

def verify(rows):
    digest=hashlib.sha256()
    n=0
    for row in rows:
        a,b=standard(row),transform(row)
        assert b['prompt']==a['prompt']==to_rl(row)['prompt']
        assert b['completion']==[{'role':'assistant','content':goal_line(row['question'])+a['completion'][0]['content']}]
        digest.update((json.dumps(b['prompt']+b['completion'],ensure_ascii=False,sort_keys=True)+'\n').encode())
        n+=1
    expected=load_config('audit.json')
    if n!=6973 or digest.hexdigest()!=expected['sha256']:raise ValueError('Target digest or order changed')
    print('Verified',n,digest.hexdigest())

if __name__=='__main__':
    import torch,importlib.metadata
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]<8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native NVIDIA BF16 is required')
    for spec in Path('requirements-lock.txt').read_text().splitlines():
        if '==' not in spec:continue
        name,version=spec.split('==',1)
        if name in {'torch','transformers','peft','trl','accelerate','datasets','vllm'} and importlib.metadata.version(name).split('+')[0]!=version:
            raise RuntimeError('Version mismatch: '+spec)
    memory_decision()
    assert_grpo_pair()
    verify(training_dataset())
    train_sft.to_sft=transform
    train_sft.main()
