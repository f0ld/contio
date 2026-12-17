#!/usr/bin/env bash
# Print one section of CHANGELOG.md without its heading: a version (0.4.3) or Unreleased.
#
#   scripts/changelog-section.sh 0.4.3
#   scripts/changelog-section.sh Unreleased
set -euo pipefail
cd "$(dirname "$0")/.."

want="${1:?usage: scripts/changelog-section.sh <version|Unreleased>}"
awk -v want="$want" '
  /^## \[/ { if (on) exit; on = index($0, "## [" want "]") == 1; next }
  on' CHANGELOG.md | sed -e '/./,$!d' | sed -e ':a' -e '/^\n*$/{$d;N;ba' -e '}'
