#!/bin/bash
# Installs the Go server, the native engine and its weights under
# ~/Library/Application Support/parakeet and (re)loads the LaunchAgent.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/Library/Application Support/parakeet"
label=pt.omelhorsite.parakeet
domain="gui/$(id -u)"
plist="$HOME/Library/LaunchAgents/$label.plist"
command -v ffmpeg >/dev/null
test -x native/parakeet
test -x parakeet-server
mkdir -p "$root" "$HOME/Library/LaunchAgents"
chmod 700 "$root"
engine="$root/engine"
stage=$(mktemp -d "$root/.install.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
next="$stage/engine"
mkdir "$next"
sums="$PWD/native/MODELS.sha256"
generator="$PWD/native/split-encoder.py"

# Clone verified local weights on APFS. Only the download route needs Swift.
if test -d "$engine/models" && (cd "$engine" && shasum -a 256 -c "$sums" >/dev/null 2>&1); then
  cp -cR "$engine/models" "$next/models"
elif test -n "${PARAKEET_MODELS:-}"; then
  cp -cR "$PARAKEET_MODELS" "$next/models"
else
  if test -d "$engine/models"; then cp -cR "$engine/models" "$next/models"; fi
  cp native/fetch-models.sh native/patch-model.swift "$sums" "$next/"
  (cd "$next" && sh fetch-models.sh && rm fetch-models.sh patch-model.swift MODELS.sha256)
fi
(cd "$next" && shasum -a 256 -c "$sums" >/dev/null)

# The six programs have relative links into models. Stage both directories
# together so a failed generation cannot publish mismatched weights.
stamp=$(cat "$sums" "$generator" | shasum -a 256 | cut -d ' ' -f1)
blocks_current() {
  test -f "$engine/blocks4/.stamp" && test "$(cat "$engine/blocks4/.stamp")" = "$stamp" || return 1
  for first in 0 4 8 12 16 20; do
    block="$engine/blocks4/$first.mlmodelc"
    test -s "$block/model.mil" && test -s "$block/coremldata.bin" && test -s "$block/weights/weight.bin" || return 1
  done
}
if blocks_current; then
  cp -cR "$engine/blocks4" "$next/blocks4"
else
  python3 - "$next" <<'PY'
import shutil, sys
if shutil.disk_usage(sys.argv[1]).free < 8 * 2**30:
    sys.exit("8 GiB of free disk space are needed to prepare the Core ML blocks.")
PY
  python3 "$generator" --batch-four "$next/models" "$next/blocks4"
  echo "$stamp" > "$next/blocks4/.stamp"
fi
install -m 700 native/parakeet "$next/parakeet"
install -m 700 parakeet-server "$stage/server"
if ! test -e "$root/client.key"; then
  openssl rand -hex 32 > "$root/client.key.new"
  mv "$root/client.key.new" "$root/client.key"
fi
test -s "$root/client.key"
chmod 600 "$root/client.key"
if ! test -e "$root/config.json"; then
  # Loopback only by default. Set PARAKEET_LISTEN_IP to add one address.
  ip="${PARAKEET_LISTEN_IP:-}"
  if test -n "$ip"; then
    python3 -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$ip"
  fi
  ffmpeg=$(command -v ffmpeg)
  cat > "$stage/config.json" <<JSON
{
  "Port": 5151,
  "ListenIP": "$ip",
  "Key": "client.key",
  "FFmpeg": "$ffmpeg",
  "Worker": ["$root/engine/parakeet", "--serve"],
  "MaxRSSMiB": 3072,
  "MinFreePct": 25,
  "IdleMinutes": 15
}
JSON
  plutil -convert xml1 -o - "$stage/config.json" >/dev/null
  mv "$stage/config.json" "$root/config.json"
fi
plutil -convert xml1 -o - "$root/config.json" >/dev/null
touch "$root/server.log"
chmod 600 "$root/config.json" "$root/server.log"
cat > "$plist.new" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>Label</key><string>$label</string>
<key>ProgramArguments</key><array><string>$root/server</string><string>$root/config.json</string></array>
<key>WorkingDirectory</key><string>$root</string>
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><true/>
<key>Nice</key><integer>5</integer>
<key>ThrottleInterval</key><integer>30</integer>
<key>SoftResourceLimits</key><dict><key>NumberOfFiles</key><integer>4096</integer></dict>
<key>StandardErrorPath</key><string>$root/server.log</string>
</dict></plist>
PLIST
plutil -lint "$plist.new"
# Darwin RENAME_SWAP exchanges non-empty directories in one operation.
# On success the EXIT trap removes the previous engine from staging.
python3 - "$next" "$engine" <<'PY'
import ctypes, os, sys
source, dest = sys.argv[1:]
if os.path.exists(dest):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renamex_np(os.fsencode(source), os.fsencode(dest), 0x00000002):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
else:
    os.rename(source, dest)
PY
mv "$stage/server" "$root/server"
mv "$plist.new" "$plist"
launchctl bootout "$domain/$label" 2>/dev/null || true
for attempt in 1 2 3 4 5; do
  sleep 1
  if launchctl bootstrap "$domain" "$plist"; then exit 0; fi
done
exit 1
