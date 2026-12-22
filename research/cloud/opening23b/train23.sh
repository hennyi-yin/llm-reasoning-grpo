set -euo pipefail
cd "$HOME"
export PYTHONUNBUFFERED=1
nvidia-smi
git clone --no-checkout https://github.com/hennyi-yin/llm-reasoning-grpo.git repo
git -C repo rev-parse HEAD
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
cp ~/train_opening.py ~/check_labels23.py .
sed -i "s/python train_goal.py/python train_opening.py/" run.sh
grep -qx "python train_opening.py" run.sh
bash ~/resume.sh
bash run.sh
bash ~/save23.sh
echo FINISHED

