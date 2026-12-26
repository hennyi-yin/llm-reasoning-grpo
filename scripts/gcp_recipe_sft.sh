#!/usr/bin/env bash
# Launch and follow rounds 35 to 45 on one Google Cloud Spot GPU VM.
#   ROUND=36 PROJECT=... IMAGE_FAMILY=... bash scripts/gcp_recipe_sft.sh \
#     create|upload|status|resume|fetch|delete
# Rounds 36 to 45 need an inputs archive (scripts/pack_recipe_{controls,seeds,after,base,olmo,repeat,length,filler,mix,shorten}_inputs.sh)
# here before create. Create also packs the committed code, so the VM needs no access to the
# repository. Run upload after create; the VM waits up to an hour for each file.
# Cost guards: Spot price, a per-boot run limit, and a total-minutes limit kept on the
# disk. The VM powers itself off when it finishes or fails. Its disk remains until delete.
# The VM has no public IP. A temporary Cloud Router and NAT give it outbound access;
# they are removed by delete, or at once if no VM could be created.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${PROJECT:?set PROJECT}"
# To use another region, set both, for example REGION=us-west3 ZONES=us-west3-a.
region="${REGION:-us-central1}"
ZONES="${ZONES:-us-central1-b us-central1-c us-central1-f}"
for zone in $ZONES; do
  [[ "$zone" == "$region"-? ]] || { echo "$zone is not in $region" >&2; exit 2; }
done
ROUNDS="${ROUNDS:-3}"
MACHINE="${MACHINE:-g4-standard-48}"
BUDGET_MINUTES="${BUDGET_MINUTES:-480}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"
ROUND="${ROUND:-35}"
case "$ROUND" in
  35) name=recipe-sft; inputs= ;;
  36) name=recipe-controls; inputs=recipe-controls-inputs.tar.gz ;;
  37) name=recipe-seeds; inputs=recipe-seeds-inputs.tar.gz ;;
  38) name=recipe-after; inputs=recipe-after-inputs.tar.gz ;;
  39) name=recipe-base; inputs=recipe-base-inputs.tar.gz ;;
  40) name=recipe-olmo; inputs=recipe-olmo-inputs.tar.gz ;;
  41) name=recipe-repeat; inputs=recipe-repeat-inputs.tar.gz ;;
  42) name=recipe-length; inputs=recipe-length-inputs.tar.gz ;;
  43) name=recipe-filler; inputs=recipe-filler-inputs.tar.gz ;;
  44) name=recipe-mix; inputs=recipe-mix-inputs.tar.gz ;;
  45) name=recipe-shorten; inputs=recipe-shorten-inputs.tar.gz ;;
  *) echo "ROUND must be 35 to 45" >&2; exit 2 ;;
esac
evidence="$name-evidence.tar.gz"
code="$name-code.bundle"
vm="$name-$ROUND"
router="$vm-router"
nat="$vm-nat"
gc() { "${GCLOUD:-gcloud}" --project="$PROJECT" "$@"; }
vm_zone() {
  local zone
  zone="$(gc compute instances list --filter="name=$vm" --format='value(zone.basename())')"
  [[ -n "$zone" ]] || { echo "$vm does not exist" >&2; return 1; }
  echo "$zone"
}
has_router() {
  [[ -n "$(gc compute routers list --filter="name=$router AND region:$region" --format='value(name)')" ]]
}
network_up() {
  has_router || gc compute routers create "$router" --region="$region" --network=default
  [[ -n "$(gc compute routers nats list --router="$router" --region="$region" --format='value(name)')" ]] ||
    gc compute routers nats create "$nat" --router="$router" --region="$region" \
      --auto-allocate-nat-external-ips --nat-custom-subnet-ip-ranges=default
}
# Deleting the router also deletes the NAT configured on it.
network_down() { if has_router; then gc compute routers delete "$router" --region="$region" --quiet; fi; }
create_vm() {
  gc compute instances create "$vm" --zone="$1" --machine-type="$MACHINE" --no-address \
    --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
    --max-run-duration="${BUDGET_MINUTES}m" --no-service-account --no-scopes \
    --image-family="$IMAGE_FAMILY" --image-project="$IMAGE_PROJECT" \
    --boot-disk-size=150GB --boot-disk-type="${DISK_TYPE:-hyperdisk-balanced}" \
    --metadata="commit=$commit,name=$name,inputs-sha256=$inputs_sha,code-sha256=$code_sha,budget-minutes=$BUDGET_MINUTES,install-nvidia-driver=True" \
    --metadata-from-file=startup-script=scripts/gcp_recipe_sft_startup.sh
}

case "${1:?create|upload|status|resume|fetch|delete}" in
  create)
    : "${IMAGE_FAMILY:?set IMAGE_FAMILY to an image with a working NVIDIA driver}"
    commit="$(git rev-parse HEAD)"
    inputs_sha=none
    if [[ -n "$inputs" ]]; then inputs_sha="$(sha256sum "$inputs" | cut -d' ' -f1)"; fi
    # The protocol check reads the first commit of the manifest, and the final questions are on
    # the research branch, so send that branch and the full history.
    [[ "$(git rev-parse --is-shallow-repository)" == false ]] || { echo "Needs a full clone" >&2; exit 1; }
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "Commit the changes first" >&2; exit 1; }
    git bundle create -q "$code" HEAD refs/remotes/origin/codex/research-handoff
    code_sha="$(sha256sum "$code" | cut -d' ' -f1)"
    [[ -z "$(gc compute instances list --filter="name=$vm" --format='value(name)')" ]] ||
      { echo "$vm already exists: use resume or delete" >&2; exit 1; }
    trap 'network_down' EXIT  # any failure below must not leave the NAT behind
    network_up
    for round in $(seq "$ROUNDS"); do
      for zone in $ZONES; do
        if output="$(create_vm "$zone" 2>&1)"; then
          trap - EXIT
          echo "$output"; echo "CREATED $zone"; exit 0
        fi
        echo "$output" >&2
        # Retry only a shortage. Policy, quota and argument errors need a person.
        grep -qiE 'ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout' <<<"$output" || exit 1
      done
      if (( round < ROUNDS )); then sleep 180; fi
    done
    echo NO_CAPACITY; exit 3
    ;;
  upload)
    ZONE="$(vm_zone)"
    gc compute scp --zone="$ZONE" --tunnel-through-iap "$code" ${inputs:+"$inputs"} "$vm:/var/tmp/"
    ;;
  status)
    ZONE="$(vm_zone)"
    gc compute instances describe "$vm" --zone="$ZONE" --format='value(status,lastStartTimestamp)'
    gc compute instances get-serial-port-output "$vm" --zone="$ZONE" 2>/dev/null |
      grep -E 'RECIPE_|Error|error:' | tail -n 15
    ;;
  resume) ZONE="$(vm_zone)"; gc compute instances start "$vm" --zone="$ZONE" ;;
  fetch)
    ZONE="$(vm_zone)"
    gc compute scp --zone="$ZONE" --tunnel-through-iap \
      "$vm:/opt/recipe-sft/repo/$evidence" .
    sha256sum "$evidence"
    tar -tzf "$evidence" >/dev/null && echo "archive readable"
    ;;
  delete)
    [[ -f "$evidence" ]] || [[ "${FORCE:-}" == 1 ]] ||
      { echo "Fetch the evidence first, or set FORCE=1" >&2; exit 1; }
    ZONE="$(vm_zone)"
    gc compute instances delete "$vm" --zone="$ZONE" --delete-disks=all --quiet
    network_down
    gc compute instances list; gc compute disks list; gc compute routers list
    ;;
  *) echo "unknown command" >&2; exit 2 ;;
esac
