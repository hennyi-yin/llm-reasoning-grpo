set -eu
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=../pilot HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
root=$(cat scratch.txt)
~/hw4-envs/p1/bin/python merge.py "$root"
while [ ! -s fresh_base_greedy.json ]; do
 if grep -q 'Traceback' fresh_sft.log fresh_base.log 2>/dev/null; then exit 2; fi
 sleep 3
done
sleep 5
for name in main removed direct added; do
 test -s "svamp_$name.json" && continue
 ~/.venvs/hw5-p2/bin/python -u cross.py "$root" "$name" >"$name.log" 2>&1
done
