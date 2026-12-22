from pathlib import Path
s=Path('sample22.py').read_text();line="        outputs=llm.generate(prompts[i:i+120],args,use_tqdm=False)";assert s.count(line)==1
s=s.replace(line,"""        if arm in ('archive_sft','base'):
            if i % 600 == 0:
                buf=llm.generate(prompts[i:i+600],args,use_tqdm=False)
            outputs=buf[i%600:i%600+120]
        else:
            outputs=llm.generate(prompts[i:i+120],args,use_tqdm=False)""")
compile(s,'sample22.py','exec');Path('prefetch.py').write_text(s)
X=list(range(2170));Z=[]
for i in range(0,2170,120):
 if i%600==0:buf=X[i:i+600]
 Z+=buf[i%600:i%600+120]
assert X==Z