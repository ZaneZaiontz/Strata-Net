#!/bin/sh
# Installs Strata-Net from its release for this user, checked against the release's SHA256.txt, then joins a pool
# with the owner's line, using ./stratanet join (docs/POOLS.md).  Without a line it only installs.
#   sh stratanet-install.sh [strata-net:...] [--dir DIR] [--from URL|FOLDER] [--dry-run] [stratanet join options]
set -eu
release=latest
repo=ZaneZaiontz/Strata-Net
dir=${XDG_DATA_HOME:-$HOME/.local/share}/strata-net
from=
line=
dry=
n=$#
while [ "$n" -gt 0 ]; do
  arg=$1
  shift
  n=$((n - 1))
  case $arg in
    --dir | --from)
      [ "$n" -gt 0 ] || { echo "stratanet: $arg needs a value." >&2; exit 2; }
      if [ "$arg" = --dir ]; then dir=$1; else from=$1; fi
      shift
      n=$((n - 1)) ;;
    strata-net:*) line=$arg ;;
    --dry-run) dry=1 ;;
    -h | --help)
      sed -n '2,4p' "$0" | cut -c3-
      echo "DIR defaults to $dir."
      exit 0 ;;
    *) set -- "$@" "$arg" ;;
  esac
done
case $(uname -s) in
  Linux) ;;
  Darwin) echo "stratanet: a Mac cannot be a pool member yet: its engine cannot serve layers for a pool." >&2; exit 1 ;;
  *) echo "stratanet: this script is for Linux. On Windows, use stratanet-install.ps1." >&2; exit 1 ;;
esac
if [ -z "$from" ]; then
  if [ "$release" = latest ]; then
    from=https://github.com/$repo/releases/latest/download
  else
    from=https://github.com/$repo/releases/download/$release
  fi
fi
if [ -e "$dir" ] && [ ! -f "$dir/LINK_VERSION" ] && [ -n "$(ls -A "$dir")" ]; then
  echo "stratanet: $dir is not empty and holds no Strata-Net: choose another folder with --dir." >&2
  exit 1
fi
if [ -n "$dry" ]; then
  echo "stratanet (dry run): download SHA256.txt and strata-net.tar.gz from $from, check the archive, unpack it into $dir"
  [ -z "$line" ] || echo "stratanet (dry run): then run: sh $dir/stratanet join $line $*"
  exit 0
fi
get() {
  case $from in
    http://* | https://*)
      if command -v curl >/dev/null 2>&1; then curl -fL --retry 3 -o "$2" "$from/$1"; else wget -O "$2" "$from/$1"; fi ;;
    *) cp "$from/$1" "$2" ;;
  esac
}
size() {
  case $from in
    http://* | https://*)
      bytes=$(curl -fsIL "$from/$1" 2>/dev/null | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }') ;;
    *) bytes=$(wc -c < "$from/$1") ;;
  esac
  if [ -n "$bytes" ]; then echo "$((bytes / 1048576)) MB"; else echo "size unknown"; fi
}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "Downloading strata-net.tar.gz ($(size strata-net.tar.gz)) and SHA256.txt from $from ..."
get SHA256.txt "$tmp/SHA256.txt"
get strata-net.tar.gz "$tmp/strata-net.tar.gz"
want=$(sed -n 's/^\([0-9a-fA-F]\{64\}\) [ *]strata-net\.tar\.gz\r\{0,1\}$/\1/p' "$tmp/SHA256.txt" | tr A-F a-f)
have=$(sha256sum "$tmp/strata-net.tar.gz" | cut -d' ' -f1)
if [ -z "$want" ] || [ "$want" != "$have" ]; then
  echo "stratanet: strata-net.tar.gz does not match the release's SHA256.txt. Nothing was installed." >&2
  exit 1
fi
mkdir -p "$dir"
tar -xzf "$tmp/strata-net.tar.gz" -C "$dir" --strip-components=1
echo "Strata-Net $(cat "$dir/LINK_VERSION") is in $dir (checked against SHA256.txt)."
if [ -z "$line" ]; then
  echo "To join a pool: $dir/stratanet join strata-net:..."
  exit 0
fi
sh "$dir/stratanet" join "$line" "$@"
