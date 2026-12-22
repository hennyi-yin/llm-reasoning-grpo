from pathlib import Path
import torch,sys,json,time
from transformers import AutoTokenizer,AutoModelForCausalLM
from src.prompts import build_messages
name=sys.argv[1]
base='models/'+name
tok=AutoTokenizer.from_pretrained(base,padding_side='left')
m=AutoModelForCausalLM.from_pretrained(base,dtype=torch.float16).to('cuda').eval()
for tag in sys.argv[2:]:
    data=json.load(open(tag.split('_')[0]+'.json'))
    path=Path(tag+'_'+name+'.json')
    if path.exists():continue
    prompts=[tok.apply_chat_template(build_messages((r['Body']+' '+r['Question']).strip()),tokenize=False,add_generation_prompt=True)+('The question asks' if tag.endswith('_ask') else '') for r in data]
    rows=[]; start=time.time()
    for j in range(0,len(data),64):
        inputs=tok(prompts[j:j+64],padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            y=m.generate(**inputs,do_sample=False,temperature=None,top_k=None,top_p=None,repetition_penalty=1.0,max_new_tokens=512,pad_token_id=tok.pad_token_id,use_cache=True)
        for r,t in zip(data[j:j+64],y[:,inputs.input_ids.shape[1]:].tolist(),strict=True):
            n=next((i+1 for i,v in enumerate(t) if v in [151645,151643]),len(t))
            rows.append(dict(id=r['ID'],text=tok.decode(t[:n],skip_special_tokens=True),tokens=n,cut=t[n-1] not in [151645,151643]))
        print(name,tag,len(rows),round(time.time()-start,2),len(t),flush=True)
        path.with_suffix('.tmp').write_text(json.dumps(rows))
    path.with_suffix('.tmp').rename(path)
