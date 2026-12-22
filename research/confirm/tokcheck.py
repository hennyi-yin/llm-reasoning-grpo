from tokenizers import Tokenizer
from pathlib import Path
import json
base=next((Path.home()/'.cache/huggingface/hub').glob('models--Qwen*/snapshots/*/tokenizer.json'))
a,b=map(Tokenizer.from_file,map(str,[base,'models/main/tokenizer.json']))
for n in ['invariance','bridge','fresh','svamp']:
    prompts=['<|im_start|>user\n'+(r['Body']+' '+r['Question']).strip()+'\n\nSolve the problem step by step, then give the final answer as \\boxed{answer}.<|im_end|>\n<|im_start|>assistant\n' for r in json.load(open(n+'.json'))]
    print(n,len(prompts),sum(x.ids!=y.ids for x,y in zip(a.encode_batch(prompts),b.encode_batch(prompts))))
