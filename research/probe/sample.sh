set -eu
export PYTHONPATH=../pilot HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
~/hw4-envs/p1/bin/python - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as pq
t=pq.read_table(Path.home()/'.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet').to_pylist()
q={i:t[i] for i in json.load(open('../pilot/split.json'))['dev'] if str(i) not in json.load(open('../pilot/questions.json'))}
assert len(q)==436
json.dump(q,open('questions.json','w'))
PY
~/.venvs/hw5-p2/bin/python -u ../pilot/fast.py sft
