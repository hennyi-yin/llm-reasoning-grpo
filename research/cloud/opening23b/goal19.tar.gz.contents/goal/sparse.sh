set -eu
git config core.sparseCheckout true
git config core.sparseCheckoutCone false
printf '%s\n' '/src/' '/tests/' '/docs/frozen_manifest.json' '/configs/' '/splits/' '/scripts/runtime_env.sh' '/requirements-lock.txt' >.git/info/sparse-checkout
git read-tree -mu HEAD
