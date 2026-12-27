#!/usr/bin/env bash
# build.sh <linux|macos> <tool> <version> <out-dir> [channel]: builds the tool's release archives
# with the `blood` on PATH for the Anomaly Releases channel (dev or stable, default stable) their
# READMEs name. Runs only in build jobs (no secrets, no id-token).
#
# Builds in a trimmed copy of the repo (std, pkg/*, apps/<tool>, the release scripts and
# .github/release/tools.json, whose homepage the README links) at the same paths so each per-target
# `blood load --stage-only .` skips the compiler and unrelated workspace members. linux runs
# tools/build-linux-tarballs.sh (linux-x64, linux-x64-baseline, linux-arm64); macos runs
# tools/build-macos-tarball.sh (macos-arm64). Both gate every archive with
# tools/check-release-tarball.sh --strict and check it prints `<tool> <version>`.
. "$(dirname "$0")/lib.sh"

os=$1 tool=$2 version=$3 out=$4 channel=${5:-stable}
app=$(app_of "$tool")
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
work="${RUNNER_TEMP:?}/workspace"
rm -rf "$work"
mkdir -p "$work/apps" "$work/tools" "$work/.github/release"
cp -R "$root/std" "$root/pkg" "$root/LICENSE" "$root/UNICODE-LICENSE.txt" "$root/THIRD-PARTY-NOTICES.md" "$work/"
cp -R "$root/apps/$app" "$work/apps/"
cp "$root"/tools/{build-linux-tarballs,build-macos-tarball,release-tarball-lib,check-release-tarball,release-readme}.sh \
  "$root/tools/win-release-targets.tsv" "$work/tools/"
cp "$root/.github/release/tools.json" "$work/.github/release/"
echo "Workspace { members: [\"std\", \"pkg/**\", \"apps/$app\"] }" > "$work/workspace.blood"
cd "$work"
case $os in
  linux)
    sh tools/build-linux-tarballs.sh --channel "$channel" --app "$app" "$tool" "$version" blood "$out"
    ;;
  macos)
    sh tools/build-macos-tarball.sh --channel "$channel" --app "$app" "$tool" "$version" blood "$out"
    ;;
  *) die "Unknown os $os." ;;
esac
rm -f "$out"/SHA256SUMS-*.txt
ls -l "$out"
