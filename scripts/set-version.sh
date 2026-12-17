#!/usr/bin/env bash
# Set the version in the four places that carry it (and the lockfiles).
# Used by release.sh and by the edge build in CI.
#
#   scripts/set-version.sh 0.4.4
#   scripts/set-version.sh 0.4.4-edge.17
set -euo pipefail
cd "$(dirname "$0")/.."

v="${1:?usage: scripts/set-version.sh <version, e.g. 0.4.4 or 0.4.4-edge.17>}"
[[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || { echo "version must look like 0.4.4 or 0.4.4-edge.17" >&2; exit 1; }

sed -i -E "0,/^version = \".*\"/s//version = \"$v\"/" Cargo.toml apps/gui/src-tauri/Cargo.toml
sed -i -E "0,/\"version\": \".*\"/s//\"version\": \"$v\"/" apps/gui/src-tauri/tauri.conf.json apps/gui/package.json
(cd apps/gui && npm install --package-lock-only --silent)
cargo update --workspace --quiet
