#!/bin/bash
# The programs of the Linux zip or the Qwen 4 one on old distributions (the docker images given): strata --version and
# --families with the CUDA libraries of setup.py's CUDA_WHEELS, strata --geometry against BUILD.json's "shape" (without
# one: flash_next), and ldd -r on each program (every library and symbol version resolves; strata-vision's libcuda.so.1
# is the NVIDIA driver's, which a container has not).
#
#   .github/scripts/linux_floor.sh <unzipped strata-linux-x64.zip or strata-qwen4-linux-x64.zip> <the wheels' nvidia/cu13/lib> <image>...
set -euo pipefail
dir=$1 lib=$2
shift 2
fail=0
for img in "$@"; do
  echo "=== $img"
  # shellcheck disable=SC2016
  if ! docker run --rm -v "$dir:/x:ro" -v "$lib:/cuda:ro" -e LD_LIBRARY_PATH=/cuda "$img" sh -c '
      grep -m1 PRETTY_NAME /etc/os-release; ldd --version | head -1
      /x/strata --version && /x/strata --families || exit 1
      want=$(sed -n "s/.*\"shape\": \"\([a-z0-9_]*\)\".*/\1/p" /x/BUILD.json)
      shape=$(/x/strata --geometry) || exit 1
      [ "$shape" = "${want:-flash_next}" ] || { echo "strata is built for $shape, not ${want:-flash_next}"; exit 1; }
      bad=0
      for f in /x/strata*; do
        miss=$(ldd -r "$f" 2>&1 | grep -E "not found|undefined symbol" |
               grep -vE "libcuda\.so\.1 => not found|undefined symbol: cu[A-Z]" || true)
        if [ -z "$miss" ]; then echo "$f: every library and symbol version resolves"; else echo "$f:"; echo "$miss"; bad=1; fi
      done
      exit $bad'; then
    echo "::error::the Linux zip does not run on $img"
    fail=1
  fi
done
exit $fail
