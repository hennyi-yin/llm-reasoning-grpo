"""CPU-only self-test in a disposable extracted job directory."""
import os,sys,json,subprocess,tempfile,tarfile
from pathlib import Path
source=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as root:
    with tarfile.open(source/'cloud-job.tar.gz') as t:t.extractall(root,filter='data')
    os.chdir(Path(root)/'confirm')
    for manifest in ['frozen.sha256','cross.sha256']:
        subprocess.run(['sha256sum','-c',manifest],check=True)
    for ds in ['fresh','svamp']:
        data=json.load(open(ds+'.json'))[:8]
        Path(ds+'.json').write_text(json.dumps(data))
        for arm in ['main','direct','added','removed','base_greedy','sft_greedy','sft_high','sft_low']:
            rows=[]
            for j,d in enumerate(data):
                ans=d['Answer'] if arm not in ('added','removed') else d['Answer']+1
                rows.extend([dict(id=d['ID'],tokens=2,text='\\boxed{'+str(ans)+'}',lp=[-.1,-.2],cut=False,short=None)]*(2 if arm=='sft_high' else 1))
            Path(ds+'_'+arm+'.json').write_text(json.dumps(rows))
    for file,args in [('score.py',['fresh','svamp']),('score_cross.py',[])]:
        subprocess.run([sys.executable,file,*args],check=True,stdout=subprocess.DEVNULL)
    assert json.load(open('fresh_cross_summary.json'))['512']['delta']['removed-main']['all']['pp'][0]==-100
    assert json.load(open('svamp_summary.json'))['strict']['stats']['first'][0]==8
    print('Synthetic fixture passed')
