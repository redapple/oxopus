#!/bin/sh
# The text of one version in CHANGELOG.md: tools/changelog_section.sh 0.1.0
set -eu
cd "$(dirname "$0")/.."
text=$(awk -v v="## [$1]" 'index($0, v) == 1 { on = 1; next } on && (/^## \[/ || /^\[/) { exit } on' CHANGELOG.md)
[ -n "$text" ] || { echo "CHANGELOG.md has no section for $1" >&2; exit 1; }
printf '%s\n' "$text"
