#!/bin/bash
# Builds and installs on this Mac. PARAKEET_MODELS may point at an already
# verified models folder to clone instead of downloading 603 MiB.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/Library/Application Support/parakeet"
go build -trimpath -o parakeet-server .
native/build.sh
ops/install.sh
port=$(plutil -extract Port raw "$root/config.json")
curl --noproxy '*' -fs --max-time 5 --retry 5 --retry-connrefused "http://127.0.0.1:$port/health"
rm -rf native/tmp
