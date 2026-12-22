set -eu
cd ~/confirm
source .gpu-env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONPATH=../pilot TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=2
python generic.py main switch_generic svamp_generic
echo complete
