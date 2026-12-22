from check3 import *
r={}
for arm in ['sft','main']:
    _,x,u=measure_output('svamp','plain_'+arm)
    _,y,v=measure_output('svamp','ask_'+arm)
    r[arm]=dict(plain=u,ask=v,change=compare(y,x))
    if arm=='sft':a,b=x,y
    else:r.update(plain_grpo=compare(x,a),ask_grpo=compare(y,b),interaction=compare(y-x,b-a))
print(r)
(root/'sft_effect.json').write_text(json.dumps(r,indent=2))
