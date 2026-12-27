#!/usr/bin/env bash
# publish.sh <tool> <version> <channel> <dir>: publishes every target tools.json lists for the tool
# from <dir>/<tool>-<version>-<target>.{tar.gz,zip} to Anomaly Releases with the job's OIDC token.
. "$(dirname "$0")/lib.sh"

tool=$1 version=$2 channel=$3 dir=$4
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "No version to publish for $tool."
args=()
while read -r target; do
  ext=tar.gz
  [[ "$target" == windows-* ]] && ext=zip
  file="$dir/$tool-$version-$target.$ext"
  [ -f "$file" ] || die "The build made no $file."
  args+=(--target "$target=$file")
done < <(jq -r --arg t "$tool" '.[$t].targets[]' "$(dirname "$0")/tools.json")
jq -n --arg channel "$channel" --arg version "$version" \
  '{channel: $channel, version: $version, distributions: [{kind: "direct"}]}' > release.json
# Run the vendored Anomaly Releases CLI client (2026-12-04,
# plus a local patch validating bearer tokens before writing session.curl) so
# OIDC jobs execute only reviewed code from .github/release/. Review upstream
# diffs before updating it and drop the local patch once fixed upstream.
bash "$(dirname "$0")/release-client.sh" publish \
  --app "$tool" --artifact cli --release release.json --verify-downloads "${args[@]}"
