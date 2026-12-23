#!/usr/bin/env bash
# Launch and follow round 35 on one Google Cloud Spot GPU VM.
#   PROJECT=... IMAGE_FAMILY=... bash scripts/gcp_recipe_sft.sh create|status|resume|fetch|delete
# Cost guards: Spot price, a per-boot run limit, and a total-minutes limit kept on the
# disk. The VM powers itself off when it finishes or fails. Its disk remains until delete.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${PROJECT:?set PROJECT}"
ZONE="${ZONE:-us-central1-b}"
MACHINE="${MACHINE:-g4-standard-48}"
BUDGET_MINUTES="${BUDGET_MINUTES:-480}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"
vm=recipe-sft-35
gc() { "${GCLOUD:-gcloud}" --project="$PROJECT" "$@"; }

case "${1:?create|status|resume|fetch|delete}" in
  create)
    : "${IMAGE_FAMILY:?set IMAGE_FAMILY to an image with a working NVIDIA driver}"
    commit="$(git rev-parse HEAD)"
    git fetch -q origin
    [[ -n "$(git branch -r --contains "$commit")" ]] || { echo "Push $commit first" >&2; exit 1; }
    [[ -z "$(gc compute instances list --filter="name=$vm" --format='value(name)')" ]] ||
      { echo "$vm already exists: use resume or delete" >&2; exit 1; }
    gc compute instances create "$vm" --zone="$ZONE" --machine-type="$MACHINE" \
      --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
      --max-run-duration="${BUDGET_MINUTES}m" --no-service-account --no-scopes \
      --image-family="$IMAGE_FAMILY" --image-project="$IMAGE_PROJECT" \
      --boot-disk-size=150GB --boot-disk-type="${DISK_TYPE:-hyperdisk-balanced}" \
      --metadata="commit=$commit,budget-minutes=$BUDGET_MINUTES,install-nvidia-driver=True" \
      --metadata-from-file=startup-script=scripts/gcp_recipe_sft_startup.sh
    ;;
  status)
    gc compute instances describe "$vm" --zone="$ZONE" --format='value(status,lastStartTimestamp)'
    gc compute instances get-serial-port-output "$vm" --zone="$ZONE" 2>/dev/null |
      grep -E 'RECIPE_|Error|error:' | tail -n 15
    ;;
  resume) gc compute instances start "$vm" --zone="$ZONE" ;;
  fetch)
    gc compute scp --zone="$ZONE" ${IAP:+--tunnel-through-iap} \
      "$vm:/opt/recipe-sft/repo/recipe-sft-evidence.tar.gz" .
    sha256sum recipe-sft-evidence.tar.gz
    tar -tzf recipe-sft-evidence.tar.gz >/dev/null && echo "archive readable"
    ;;
  delete)
    [[ -f recipe-sft-evidence.tar.gz ]] || [[ "${FORCE:-}" == 1 ]] ||
      { echo "Fetch the evidence first, or set FORCE=1" >&2; exit 1; }
    gc compute instances delete "$vm" --zone="$ZONE" --delete-disks=all --quiet
    gc compute instances list; gc compute disks list
    ;;
  *) echo "unknown command" >&2; exit 2 ;;
esac
