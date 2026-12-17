#!/usr/bin/env bash
# Write the manifest Tauri's updater reads (latest.json) for one signed AppImage.
#
#   scripts/updater-manifest.sh <version> <app.AppImage> <download url> <notes file> > latest.json
#
# The signature is the .sig file that `tauri build` writes next to the AppImage
# when TAURI_SIGNING_PRIVATE_KEY is set.
set -euo pipefail

version="${1:?version}"; appimage="${2:?AppImage}"; url="${3:?download url}"; notes="${4:?notes file}"
[[ -f "$appimage.sig" ]] || { echo "$appimage.sig missing: was the build signed?" >&2; exit 1; }

python3 - "$version" "$appimage.sig" "$url" "$notes" <<'PY'
import datetime, json, sys
version, sig, url, notes = sys.argv[1:]
print(json.dumps({
    "version": version,
    "notes": open(notes).read().strip(),
    "pub_date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "platforms": {"linux-x86_64": {"signature": open(sig).read().strip(), "url": url}},
}, indent=2))
PY
