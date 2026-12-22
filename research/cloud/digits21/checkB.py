import struct,json,glob
for f in glob.glob('checkpoints/grpo/checkpoint-*/adapter_model.safetensors'):
 with open(f,'rb') as b:
  h=json.loads(b.read(struct.unpack('<Q',b.read(8))[0]));d=b.read();v=[d[s:e] for k,r in h.items() if 'lora_B' in k for s,e in [r['data_offsets']]];print(f,len(v),sum(any(x) for x in v))