from pathlib import Path
import hashlib,json,tarfile,urllib.request
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
import torch
base=snapshot_download('Qwen/Qwen2.5-1.5B-Instruct',revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306',cache_dir=str(Path.home()/'.cache/huggingface/hub'),allow_patterns=['*.json','*.safetensors','merges.txt','LICENSE'])
for arm in ['sft','grpo','ablation']:
    target=Path(arm);target.mkdir(exist_ok=True)
    release='https://github.com/hennyi-yin/llm-reasoning-grpo/releases/download/v1.0.0/'+arm+'-adapter.tar.gz'
    meta=json.load(open('../repo/results/selected_'+arm+'.json'))['artifact_sha256']
    if not all((target/f).is_file() and hashlib.sha256((target/f).read_bytes()).hexdigest()==h for f,h in meta.items()):
        archive=arm+'.tar.gz'
        urllib.request.urlretrieve(release,archive)
        with tarfile.open(archive) as t:
            for f,h in meta.items():
                assert f in ['adapter_config.json','adapter_model.safetensors']
                b=t.extractfile(f).read()
                assert hashlib.sha256(b).hexdigest()==h
                (target/f).write_bytes(b)
dest=Path('../merged')
if not (dest/'ready').exists():
    m=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16)
    m=PeftModel.from_pretrained(m,'sft').merge_and_unload(safe_merge=True)
    m.save_pretrained(dest)
    AutoTokenizer.from_pretrained(base).save_pretrained(dest)
    (dest/'ready').touch()
