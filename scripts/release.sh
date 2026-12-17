#!/usr/bin/env bash
# Cut a release: set the version everywhere, turn CHANGELOG.md's Unreleased
# section into the version's section, commit, tag. Pushing the tag makes GitHub
# Actions build the signed AppImage and publish the release with that section
# as its notes (.github/workflows/release.yml).
#
#   scripts/release.sh 0.4.0          # then: git push origin main v0.4.0
set -euo pipefail
cd "$(dirname "$0")/.."

v="${1:?usage: scripts/release.sh <version, e.g. 0.4.0>}"
[[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like 0.4.0" >&2; exit 1; }
[[ "$(git branch --show-current)" == main ]] || { echo "release from main" >&2; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "commit or stash your changes first" >&2; exit 1; }
git rev-parse -q --verify "refs/tags/v$v" >/dev/null && { echo "tag v$v exists" >&2; exit 1; }

[[ -n "$(scripts/changelog-section.sh Unreleased)" ]] || { echo "CHANGELOG.md: the Unreleased section is empty" >&2; exit 1; }

scripts/set-version.sh "$v"
cargo check --workspace --quiet

# Unreleased becomes this version's section, with a new empty Unreleased above it
sed -i "s/^## \[Unreleased\]$/## [Unreleased]\n\n## [$v] - $(date +%F)/" CHANGELOG.md

git add Cargo.toml Cargo.lock apps/gui/src-tauri/Cargo.toml apps/gui/src-tauri/tauri.conf.json apps/gui/package.json apps/gui/package-lock.json CHANGELOG.md
git commit -q -m "Release v$v"
git tag -a "v$v" -m "contio v$v"
echo "tagged v$v; publish with: git push origin main v$v"
