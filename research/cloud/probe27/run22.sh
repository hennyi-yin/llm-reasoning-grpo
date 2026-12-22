set -euo pipefail
cd "$HOME"
export PYTHONUNBUFFERED=1
nvidia-smi
git clone --no-checkout https://github.com/hennyi-yin/llm-reasoning-grpo.git repo
git -C repo rev-parse HEAD
test "$(git -C repo rev-parse HEAD)" = aad67403dd34bfbb892f15fac7f03495c880af88
curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-gnu.tar.gz -o uv.tar.gz
tar xzf uv.tar.gz
export PATH="$PWD/uv-x86_64-unknown-linux-gnu:$PATH"
uv venv --python 3.12 env
source env/bin/activate
unset CUDA_HOME
git -C repo show HEAD:requirements-lock.txt >lock
uv pip install --no-deps -r lock
uv pip check
bash goal/prepare.sh
cd goal/experiment
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ libpython3.12-dev
export CPATH=/usr/include/python3.12:/usr/include
source scripts/runtime_env.sh
cp ~/sample22.py .
python compare.py controls
for arm in old direct archive_sft base; do python sample22.py "$arm"; done
for arm in archive_sft direct old; do cp models/$arm/merge_manifest.json ~/data22/$arm.meta; done
cd ~/data22
test $(ls *.gz|wc -l) = 248
sha256sum *.gz *.meta >hashes
echo FINISHED22
