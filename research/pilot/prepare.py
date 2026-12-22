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
Path('questions.json').write_text(json.dumps({i:data[i] for i in ids}))
model=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16)
model=PeftModel.from_pretrained(model,'../adapter').merge_and_unload()
model.save_pretrained('../merged')
tok.save_pretrained('../merged')
