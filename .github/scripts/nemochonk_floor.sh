#!/bin/bash
# Runs the NemoChonk Linux zip's program on old distributions (the docker images given), with the CUDA libraries of
# setup.py's CUDA_WHEELS and no graphics card.  Checks that --version prints this release, --help works, a missing model
# is refused by name, and ldd -r finds every library and symbol version.
#
#   .github/scripts/nemochonk_floor.sh <unzipped strata-nemochonk-gguf-linux-x64.zip> <the wheels' nvidia/cu13/lib> \
#       <LINK_VERSION> <image>...
set -euo pipefail
dir=$1 lib=$2 link=$3
shift 3
fail=0
for img in "$@"; do
  echo "=== $img"
  # shellcheck disable=SC2016
  if ! docker run --rm -v "$dir:/x:ro" -v "$lib:/cuda:ro" -e LD_LIBRARY_PATH=/cuda -e LINK="$link" "$img" sh -c '
      f=/x/strata-nemochonk
      grep -m1 PRETTY_NAME /etc/os-release
      said=$($f --version) || exit 1
      echo "$said"
      [ "$said" = "strata-nemochonk $LINK" ] || { echo "not the release $LINK"; exit 1; }
      $f --help > /tmp/help 2>&1 || { cat /tmp/help; exit 1; }
      if $f --info --model /no-such-model > /tmp/info 2>&1; then echo "a missing model was accepted"; exit 1; fi
      cat /tmp/info
      grep -q "no-such-model" /tmp/info || { echo "the refusal does not name the missing model"; exit 1; }
      miss=$(ldd -r "$f" 2>&1 | grep -E "not found|undefined symbol" || true)
      [ -z "$miss" ] || { echo "$miss"; exit 1; }
      echo "$f: every library and symbol version resolves"'; then
    echo "::error::the NemoChonk Linux zip does not run on $img"
    fail=1
  fi
done
exit $fail
