#!/usr/bin/env bash
# plan.sh <tool|changed>: writes the build matrix to $GITHUB_OUTPUT. A tool name plans that tool;
# `changed` plans every tool whose apps/<tool>/ or tools.json entry the pull request touches, and
# adds a full-target `bgrep` canary when shared tool-release scripts or seed.json change without a
# full-target tool already planned. Each entry carries the
# tool's own version, read from its source and checked against `<tool> --version` by the build.
. "$(dirname "$0")/lib.sh"

want=$1
cd "$(dirname "$0")/../.."
mapfile -t all < <(jq -r 'keys[]' .github/release/tools.json)
# Homebrew refuses a desc of 80 characters or more; fail on every PR, not at the stable push.
long=$(jq -r 'to_entries[] | select((.value.summary | length) >= 80) | .key' .github/release/tools.json)
[ -z "$long" ] || die "tools.json summaries must be under 80 characters (Homebrew): $long"

if [ "$want" = changed ]; then
  changed=$(git diff --name-only HEAD^1 HEAD)
  declare -A seen=()
  tools=()
  add_tool() {
    local t=$1
    if [ -z "${seen[$t]+x}" ]; then
      seen[$t]=1
      tools+=("$t")
    fi
  }
  for tool in "${all[@]}"; do
    app=$(app_of "$tool")
    grep -q "^apps/$app/" <<< "$changed" && add_tool "$tool"
  done
  if grep -qx '\.github/release/tools\.json' <<< "$changed"; then
    if git cat-file -e HEAD^1:.github/release/tools.json 2>/dev/null; then
      old_tools_json=$(git show HEAD^1:.github/release/tools.json) ||
        die "Could not read HEAD^1:.github/release/tools.json"
      changed_meta_out=$(jq -rn --argjson old "$old_tools_json" --slurpfile new .github/release/tools.json '
        ($new[0] // {}) as $n |
        ($n | keys[]) as $k |
        select(($old[$k] // null) != $n[$k]) | $k
      ') || die "Could not diff .github/release/tools.json against HEAD^1"
      changed_meta=()
      if [ -n "$changed_meta_out" ]; then
        mapfile -t changed_meta <<< "$changed_meta_out"
      fi
      for tool in "${changed_meta[@]}"; do
        [ -n "$tool" ] && add_tool "$tool"
      done
    else
      add_tool bgrep
    fi
    if [ "${#tools[@]}" -eq 0 ]; then
      add_tool bgrep
    fi
  fi
  # Shared tool-release workflow/script or seed.json changes ensure at least one full-target
  # canary (bgrep: Linux x64, baseline, arm64, macOS arm64, Windows x64) is planned, avoiding
  # 63-job PR matrix fan-out while still exercising every target end-to-end.
  if grep -Eq '^(\.github/release/(build|lib|plan|publish|push-aur|push-homebrew|release-client|seed|stage-aur|stage-homebrew|with-secrets)\.sh$|\.github/release/seed\.json$|\.github/workflows/(release-tool|tool-windows-release)\.yml$|tools/(build-linux-tarballs|build-macos-tarball|release-tarball-lib|check-release-tarball|release-readme|win-release-smoke)\.sh$|tools/win-release-)' <<< "$changed"; then
    has_win=false
    for tool in "${tools[@]}"; do
      if jq -e --arg t "$tool" '.[$t].targets | index("windows-x64") != null' .github/release/tools.json > /dev/null; then
        has_win=true
        break
      fi
    done
    if [ "${#tools[@]}" -eq 0 ] || [ "$has_win" != true ]; then
      add_tool bgrep
    fi
  fi
else
  tool_field "$want" summary > /dev/null
  tools=("$want")
fi

entries=()
for tool in "${tools[@]}"; do
  version=$(version_of "$tool")
  entries+=("$(jq -cn --arg t "$tool" --arg v "$version" --argjson targets "$(jq -c --arg t "$tool" '.[$t].targets' .github/release/tools.json)" \
    '{tool: $t, version: $v, targets: $targets}')")
done
matrix=$(printf '%s\n' "${entries[@]}" | jq -cs 'map(select(. != null))')
{
  echo "tools=$matrix"
  echo "windows=$(jq -c 'map(select(.targets | index("windows-x64")))' <<< "$matrix")"
  echo "version=$(jq -r 'if length == 1 then .[0].version else "" end' <<< "$matrix")"
} >> "$GITHUB_OUTPUT"
jq . <<< "$matrix"
