from pathlib import Path
import sys,os,json,urllib.request,hashlib,tarfile
from concurrent.futures import ThreadPoolExecutor
def check(name):
    meta=json.loads(Path('experiment/references/selected_'+name+'.json').read_text())
    dest=Path('experiment/references')/name
    dest.mkdir(exist_ok=True)
    archive=dest/'archive.tar.gz'
    if not archive.exists():
        f=archive.with_suffix('.part')
        urllib.request.urlretrieve('https://github.com/hennyi-yin/llm-reasoning-grpo/releases/download/v1.0.0/'+name+'-adapter.tar.gz',f)
        f.rename(archive)
    with tarfile.open(archive) as t:
        for k,digest in meta['artifact_sha256'].items():
            assert hashlib.sha256(t.extractfile(k).read()).hexdigest()==digest
    return [name,meta['checkpoint'],meta['artifact_sha256']]
with ThreadPoolExecutor(3) as pool:
    results=list(pool.map(check,['sft','grpo','ablation']))
Path('verified.json').write_text(json.dumps(results,indent=2))
print([r[:2] for r in results])
