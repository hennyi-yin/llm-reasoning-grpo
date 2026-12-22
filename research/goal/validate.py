from pathlib import Path
import pyarrow.parquet as pq
from tempfile import TemporaryDirectory
import sys,os,json
sys.path.insert(0,str(Path('experiment').resolve()))
os.chdir('experiment')
from src.training import memory_decision,assert_grpo_pair
from src.data import load_split
from src.common import load_config
from src.pipeline import validate_selection
from train_goal import verify,transform
from compare import validate_items,score
memory_decision()
assert_grpo_pair()
cfg=load_config('configs/data.yaml')['gsm8k']
def read(part):
    return pq.read_table(Path.home()/'.cache/huggingface/hub'/('datasets--'+cfg['repo'].replace('/','--'))/'snapshots'/cfg['revision']/cfg['files'][part]).to_pylist()
ds=read('train')
verify([ds[i] for i in load_split()['train']])
items=[dict(id=f'test-{i}',question=r['question'],gold=r['answer'].rsplit('####',1)[1].strip()) for i,r in enumerate(read('test'))]
validate_items(items)
print('Matched all 1319 test IDs, question hashes and gold hashes')
with TemporaryDirectory() as t:
    os.chdir(t)
    Path('followup').mkdir()
    for arm,n in [('old',10),('direct',30),('goal',20)]:
        rows=[dict(id=r['id'],correct=i<n,model=arm,question_sha256='fixture',protocol_sha256='fixture',task='gsm8k',split='test') for i,r in enumerate(items)]
        Path('followup',arm+'.json').write_text(json.dumps(rows))
    score()
    report=json.load(open('followup/report.json'))
    assert report['goal_minus_old']['n01']==report['goal_minus_direct']['n10']==10
print('Synthetic paired scoring passed.')
