#!/bin/sh
# Lends this PC to someone's pool: run it in this folder with the line the pool's owner sent,
#   ./strata-net-join.sh strata-net:...
# and later "./strata-net-join.sh pause", "resume" or "leave" (docs/POOLS.md). --dry-run prints each step instead.
cd "$(dirname "$0")" || exit 1
if [ -f terminal/setup.py ]; then
  cd terminal || exit 1
fi
if [ -x python/bin/python3 ]; then
  PYTHONNOUSERSITE=1; export PYTHONNOUSERSITE
  unset PYTHONHOME PYTHONPATH
  exec python/bin/python3 tools/strata_net_join.py "$@"
fi
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python tools/strata_net_join.py "$@"
fi
echo "strata-net-join: Strata-Net is not set up on this PC yet (no Python in .venv): run ./setup.sh in this folder first, then run this again."
exit 1
