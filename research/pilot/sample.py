import random,json,time,sys
from pathlib import Path
from src.prompts import build_messages
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
hub=Path.home()/'.cache/huggingface/hub'
base=hub/'models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
data=pq.read_table(hub/'datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet').to_pylist()
ids=random.Random(1213).sample(json.load(open('split.json'))['dev'],64)
tok=AutoTokenizer.from_pretrained(base,padding_side='left')
model=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16).to('cuda').eval()
for arm in ['base','sft']:
    if arm=='sft':
        model=PeftModel.from_pretrained(model,'../adapter').merge_and_unload().eval()
    for j in range(0,len(ids),8):
        out=Path(f'{arm}_{j}.json')
        if out.exists():continue
        torch.manual_seed(121300+j+1000*(arm=='sft'))
        batch=ids[j:j+8]
        inputs=tok([tok.apply_chat_template(build_messages(data[i]['question']),tokenize=False,add_generation_prompt=True) for i in batch],padding=True,return_tensors='pt').to('cuda')
        start=time.time()
        with torch.inference_mode():
            y=model.generate(**inputs,do_sample=True,temperature=1.,top_p=1.,top_k=0,repetition_penalty=1.,max_new_tokens=512,num_return_sequences=8,pad_token_id=tok.pad_token_id)
        rows=[]
        for k,t in enumerate(y[:,inputs.input_ids.shape[1]:].tolist()):
            i=batch[k//8]
            rows.append(dict(id=i,gold=data[i]['answer'].split('####')[-1].strip(),text=tok.decode(t,skip_special_tokens=True),tokens=len(t)-t.count(tok.pad_token_id),cut=not any(v in model.generation_config.eos_token_id for v in t)))
        out.with_suffix('.tmp').write_text(json.dumps(rows,ensure_ascii=False))
        out.with_suffix('.tmp').rename(out)
        print(arm,j,round(time.time()-start,1),torch.cuda.max_memory_allocated()/1e9)
