"""Offline token audit only. Does not load model weights, train or generate."""
import sys, json, hashlib, os
from pathlib import Path
import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from skip_opening import SkipOpening
root=Path(__file__).resolve().parents[2]/'repo'
sys.path.insert(0,str(root))
from src.train_sft import to_sft
from src.data import load_split
cache=Path.home()/'.cache/huggingface/hub'
tok=AutoTokenizer.from_pretrained(cache/'models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306',local_files_only=True)
rows=pq.read_table(cache/'datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet').to_pylist()
indices=load_split()['train']
assert len(set(indices))==6973
eos=tok.convert_tokens_to_ids('<|im_end|>')
assert eos==tok.eos_token_id
wrap=SkipOpening(lambda x:x,eos)
lens=[];starts=[];tails=[];digest=hashlib.sha256()
for i in indices:
 r=to_sft(rows[i])
 p=tok.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True)
 full=tok.apply_chat_template(r['prompt']+r['completion'],tokenize=True)
 assert full[:len(p)]==p and len(full)<=1024
 t=torch.tensor([full]);y=t.clone();y[:,:len(p)]=-100
 new=wrap({'input_ids':t,'labels':y})['labels'][0].tolist()
 assert new==[-100]*(len(p)+8)+full[len(p)+8:]
 answer=tok.decode(full[len(p)+8:])
 if len(full)-len(p)<24:print(i,len(full)-len(p),repr(r["completion"][0]["content"]),full[len(p):])
 starts.append(len(p));lens.append(len(full));tails.append(len(full)-len(p)-8)
 digest.update((json.dumps([i,full,new],separators=(',',':'))+'\n').encode())
print('training examples',len(lens),'max length',max(lens),'masked',8*len(lens),'remaining',sum(tails),'fewest',min(tails),'digest',digest.hexdigest())
