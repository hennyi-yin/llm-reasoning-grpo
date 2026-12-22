from pathlib import Path
import json,statistics
out={}
for folder,arms in [('gcp-results',['base_greedy','sft_greedy','main','removed','direct','added']),('phase2',['plain_main','ask_main','generic_main','plain_direct','ask_direct'])]:
 for ds in ['svamp','fresh']:
    for name in arms:
        f=Path(folder)/(ds+'_'+name+'.json')
        if not f.exists():continue
        z=json.load(open(f))
        prefix={'ask':'The question asks','generic':'To solve this'}.get(name.split('_')[0],'')
        text=[prefix+(r.get('short') or r['text']) for r in z]
        v=[len(t.split('=',1)[0].split()) for t in text if '=' in t]
        out[ds+'_'+name]=dict(n=len(z),eq=len(v),first_line=sum('=' in t.splitlines()[0] for t in text if t.strip()),median=statistics.median(v),within10=sum(n<=10 for n in v))
        print(ds,name,out[ds+'_'+name])
Path('phase2/onset.json').write_text(json.dumps(out,indent=2))
