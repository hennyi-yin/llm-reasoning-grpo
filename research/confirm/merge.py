from pathlib import Path
import torch,json,sys,hashlib
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
target=Path(sys.argv[1])
base=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
for adapter in ['grpo','ablation']:
    for file,h in json.load(open('../repo/results/selected_'+adapter+'.json'))['artifact_sha256'].items():
        assert hashlib.sha256((Path(adapter)/file).read_bytes()).hexdigest()==h
for name,sft,adapter in [('main',1,'grpo'),('removed',0,'grpo'),('direct',0,'ablation'),('added',1,'ablation')]:
    out=target/name
    if (out/'ready').exists():continue
    m=AutoModelForCausalLM.from_pretrained('../merged' if sft else base,dtype=torch.bfloat16)
    m=PeftModel.from_pretrained(m,adapter)
    assert len([k for k in m.state_dict() if 'lora_A' in k])==196
    m=m.merge_and_unload(safe_merge=True)
    m.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    (out/'ready').touch()
    print(name,flush=True)
    del m
