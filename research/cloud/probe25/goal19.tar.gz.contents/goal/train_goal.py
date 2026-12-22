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
    import trl
    original = trl.SFTTrainer.__init__
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        base = self.data_collator
        vocab = self.processing_class.get_vocab()
        keep = torch.zeros(max(vocab.values())+1, dtype=torch.bool)
        for token, idx in vocab.items():
            keep[idx] = any('0' <= c <= '9' for c in token)
        def numbers_only(examples):
            batch = base(examples)
            labels = batch['labels']
            labels.masked_fill_(~keep[labels.clamp_min(0)], -100)
            assert (labels != -100).any(dim=1).all()
            return batch
        self.data_collator = numbers_only
        print('Original GSM8K completions, numeric labels only', int(keep.sum()))
    trl.SFTTrainer.__init__ = init
    train_sft.main()
