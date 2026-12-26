#!/usr/bin/env bash
# Runs as root on every boot of the VMs of rounds 35 to 44. Finished stages are skipped, so
# starting the VM again after a Spot preemption continues the same run.
set -uo pipefail
meta() { curl -fsS -H 'Metadata-Flavor: Google' \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
commit="$(meta commit)"; budget="$(meta budget-minutes)"
name="$(meta name)"; inputs_sha="$(meta inputs-sha256)"; code_sha="$(meta code-sha256)"
report="${name//-/_}"  # for example recipe_sft
state=/var/lib/recipe-sft; repo=/opt/recipe-sft/repo
mkdir -p "$state" /opt/recipe-sft
export HOME=/root PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive PATH="/root/.local/bin:$PATH"

# Billed minutes accumulate on the disk across boots. This backs up max-run-duration,
# which restarts with each boot.
( while sleep 60; do
    used=$(( $(cat "$state/minutes" 2>/dev/null || echo 0) + 1 ))
    echo "$used" > "$state/minutes"
    if (( used >= budget )); then echo "RECIPE_BUDGET_REACHED $used"; sync; poweroff; fi
    if (( used % 5 == 0 )); then
      echo "RECIPE_STATUS $used min $(tr -d '\n ' < "$repo/results/followup/work/$report/status.json" 2>/dev/null)"
    fi
  done ) &

hold() { echo "RECIPE_HOLD 30 minutes for download, then power off"; sync; sleep 1800; poweroff; }
[[ -f "$state/DONE" ]] && { echo RECIPE_DONE; hold; }

# An upload is complete once its hash matches the one given at creation.
await() {
  echo "RECIPE_WAITING_FOR $1"
  for _ in $(seq 240); do
    [[ "$(sha256sum "/var/tmp/$1" 2>/dev/null | cut -d' ' -f1)" == "$2" ]] && break
    sleep 15
  done
  echo "$2  /var/tmp/$1" | sha256sum -c -
}

setup() {
  set -e
  for _ in $(seq 60); do nvidia-smi && break; sleep 10; done
  nvidia-smi
  if [[ ! -f "$state/SETUP" ]]; then
    apt-get -o DPkg::Lock::Timeout=600 update -qq
    apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends build-essential pkg-config git curl
    apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends libpython3.12-dev || true
    curl -fsSL --retry 3 -o /tmp/uv.tar.gz \
      https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-gnu.tar.gz
    mkdir -p /root/.local/bin
    tar -xzf /tmp/uv.tar.gz -C /root/.local/bin --strip-components=1
    await "$name-code.bundle" "$code_sha"
    rm -rf "$repo"  # setup is unfinished here, so this is at most a partial copy
    git init -q "$repo"
    git -C "$repo" fetch -q "/var/tmp/$name-code.bundle" HEAD '+refs/remotes/origin/*:refs/remotes/origin/*'
    git -C "$repo" checkout -q --detach "$commit"
    touch "$state/SETUP"
  fi
  [[ "$(git -C "$repo" rev-parse HEAD)" == "$commit" ]]
  if [[ "$inputs_sha" != none && ! -f "$state/INPUTS" ]]; then
    await "$name-inputs.tar.gz" "$inputs_sha"
    tar -xzf "/var/tmp/$name-inputs.tar.gz" -C "$repo"
    touch "$state/INPUTS"
    echo RECIPE_INPUTS_READY
  fi
}

run() {
  set -e
  cd "$repo"
  unset CUDA_HOME
  [[ -d /usr/include/python3.12 ]] && export CPATH=/usr/include/python3.12:/usr/include
  bash "scripts/${report}_host.sh" all
}

# Not inside `if` or `&&`: bash ignores `set -e` there, which would hide a failed step.
( setup ); code=$?
if (( code == 0 )); then ( run ); code=$?; fi
if (( code == 0 )); then
  touch "$state/DONE"
  echo RECIPE_DONE
  cat "$repo/results/$report/"{comparison,controls,final,summary}.json 2>/dev/null
  hold
fi
echo RECIPE_FAILED
cat "$repo/results/followup/work/$report/status.json" 2>/dev/null
tail -n 60 "$(ls -t "$repo"/results/followup/work/$report/*.console.log 2>/dev/null | head -1)" 2>/dev/null
sync; poweroff
