#!/usr/bin/env bash
# compiler-verify.sh <version> <linux-dir> <macos-dir> <out-dir> \
#   <linux-manifest-digest> <linux-sha256> <macos-manifest-digest> <macos-sha256> \
#   [<windows-dir> <windows-manifest-digest> <windows-sha256>]
#
# Verifies downloaded compiler release artifacts strictly as data against the manifest and archive
# SHA-256 digests reported by their upstream jobs, joins them into <out-dir> with one deterministic
# SHA256SUMS.txt, and writes combined_digest to $GITHUB_OUTPUT (when set). When INCLUDE_WINDOWS is
# set in the environment, it must match whether the 3 Windows arguments are supplied (fail-closed).
# When INCLUDE_LINUX_ARM64=true, the optional Linux arm64 artifact is read from LINUX_ARM64_DIR
# and verified against LINUX_ARM64_MANIFEST_DIGEST and LINUX_ARM64_SHA256 (otherwise all three must
# be empty, fail-closed).
# Release metadata (UPGRADE.md, api-diff.txt, api-sigs.tar.gz) is read from META_DIR and verified
# against META_MANIFEST_DIGEST and the three per-file digests before being copied into <out-dir>.
. "$(dirname "$0")/lib.sh"

usage="usage: compiler-verify.sh <version> <linux-dir> <macos-dir> <out-dir> <linux-manifest-digest> <linux-sha256> <macos-manifest-digest> <macos-sha256> [<windows-dir> <windows-manifest-digest> <windows-sha256>]"
include_windows=${INCLUDE_WINDOWS:-}
case "$include_windows" in
  "")
    if [ $# -eq 8 ]; then
      include_windows=false
    elif [ $# -eq 11 ]; then
      include_windows=true
    else
      die "$usage"
    fi
    ;;
  true)
    [ $# -eq 11 ] || die "INCLUDE_WINDOWS=true requires 11 arguments: $usage"
    ;;
  false)
    [ $# -eq 8 ] || die "INCLUDE_WINDOWS=false requires 8 arguments: $usage"
    ;;
  *)
    die "Invalid INCLUDE_WINDOWS: '$include_windows' (expected true or false)."
    ;;
esac

version=$1
linux_dir=$2
macos_dir=$3
out_dir=$4
linux_manifest=$5
linux_sha=$6
macos_manifest=$7
macos_sha=$8
windows_dir=${9:-}
windows_manifest=${10:-}
windows_sha=${11:-}

is_semver "$version" || die "Invalid version: '$version'."
for d in "$linux_manifest" "$linux_sha" "$macos_manifest" "$macos_sha"; do
  is_sha256 "$d" || die "Invalid SHA-256 digest: '$d'."
done
if [ "$include_windows" = true ]; then
  is_sha256 "$windows_manifest" || die "Invalid Windows manifest SHA-256 digest: '$windows_manifest'."
  is_sha256 "$windows_sha" || die "Invalid Windows archive SHA-256 digest: '$windows_sha'."
fi

include_linux_arm64=${INCLUDE_LINUX_ARM64:-false}
linux_arm64_dir=${LINUX_ARM64_DIR:-}
linux_arm64_manifest=${LINUX_ARM64_MANIFEST_DIGEST:-}
linux_arm64_sha=${LINUX_ARM64_SHA256:-}
case "$include_linux_arm64" in
  true | false) ;;
  *) die "Invalid INCLUDE_LINUX_ARM64: '$include_linux_arm64' (expected true or false)." ;;
esac
if [ "$include_linux_arm64" = true ]; then
  [ -n "$linux_arm64_dir" ] || die "LINUX_ARM64_DIR is required when INCLUDE_LINUX_ARM64=true."
  is_sha256 "$linux_arm64_manifest" || die "Invalid Linux arm64 manifest SHA-256 digest: '$linux_arm64_manifest'."
  is_sha256 "$linux_arm64_sha" || die "Invalid Linux arm64 archive SHA-256 digest: '$linux_arm64_sha'."
else
  [ -z "$linux_arm64_dir" ] && [ -z "$linux_arm64_manifest" ] && [ -z "$linux_arm64_sha" ] ||
    die "LINUX_ARM64_* environment variables must be empty when INCLUDE_LINUX_ARM64=false."
fi

meta_dir=${META_DIR:-}
meta_manifest=${META_MANIFEST_DIGEST:-}
upgrade_sha=${UPGRADE_SHA256:-}
api_diff_sha=${API_DIFF_SHA256:-}
api_sigs_sha=${API_SIGS_SHA256:-}
[ -n "$meta_dir" ] || die "META_DIR is required."
[ -n "$meta_manifest" ] || die "META_MANIFEST_DIGEST is required."
[ -n "$upgrade_sha" ] || die "UPGRADE_SHA256 is required."
[ -n "$api_diff_sha" ] || die "API_DIFF_SHA256 is required."
[ -n "$api_sigs_sha" ] || die "API_SIGS_SHA256 is required."
is_sha256 "$meta_manifest" || die "Invalid META_MANIFEST_DIGEST: '$meta_manifest'."
is_sha256 "$upgrade_sha" || die "Invalid UPGRADE_SHA256: '$upgrade_sha'."
is_sha256 "$api_diff_sha" || die "Invalid API_DIFF_SHA256: '$api_diff_sha'."
is_sha256 "$api_sigs_sha" || die "Invalid API_SIGS_SHA256: '$api_sigs_sha'."

upgrade_name="UPGRADE.md"
api_diff_name="api-diff.txt"
api_sigs_name="api-sigs.tar.gz"

verify_one() {
  local platform=$1 ext=$2 dir=$3 want_manifest=$4 want_sha=$5
  local archive="blood-${version}-${platform}.${ext}"
  local sums="$dir/SHA256SUMS.txt"
  local expected_list actual_list got_manifest got_sha expected_line

  [ -d "$dir" ] || die "Missing artifact directory for $platform: $dir."
  expected_list=$(printf '%s\n%s\n' "SHA256SUMS.txt" "$archive" | LC_ALL=C sort)
  actual_list=$(cd "$dir" && find . -mindepth 1 | sed 's|^\./||' | LC_ALL=C sort)
  [ "$actual_list" = "$expected_list" ] ||
    die "Unexpected files in $platform artifact (expected: SHA256SUMS.txt, $archive; got: $(tr '\n' ' ' <<< "$actual_list"))."
  [ -f "$sums" ] && [ ! -L "$sums" ] || die "$platform SHA256SUMS.txt is not a regular file."
  [ -f "$dir/$archive" ] && [ ! -L "$dir/$archive" ] || die "$platform $archive is not a regular file."

  got_manifest=$(sha256_of "$sums")
  [ "$got_manifest" = "$want_manifest" ] ||
    die "$platform SHA256SUMS.txt digest mismatch: got $got_manifest, expected $want_manifest."

  expected_line="${want_sha}  ${archive}"
  if ! printf '%s\n' "$expected_line" | cmp -s "$sums" -; then
    die "$platform SHA256SUMS.txt contents did not match expected single-line entry for $archive."
  fi

  got_sha=$(sha256_of "$dir/$archive")
  [ "$got_sha" = "$want_sha" ] ||
    die "$archive digest mismatch: got $got_sha, expected $want_sha."
  (cd "$dir" && sha256_check SHA256SUMS.txt) || die "$platform checksum check failed."
  echo "verified $platform: $archive ($got_sha)"
}

verify_one linux-x86_64 tar.gz "$linux_dir" "$linux_manifest" "$linux_sha"
if [ "$include_linux_arm64" = true ]; then
  verify_one linux-arm64 tar.gz "$linux_arm64_dir" "$linux_arm64_manifest" "$linux_arm64_sha"
fi
verify_one macos-arm64 tar.gz "$macos_dir" "$macos_manifest" "$macos_sha"
if [ "$include_windows" = true ]; then
  verify_one windows-x86_64 zip "$windows_dir" "$windows_manifest" "$windows_sha"
fi

[ -d "$meta_dir" ] && [ ! -L "$meta_dir" ] ||
  die "META_DIR is not a directory (or is a symlink): '$meta_dir'."
meta_expected_list=$(printf '%s\n' "SHA256SUMS.txt" "$upgrade_name" "$api_diff_name" "$api_sigs_name" | LC_ALL=C sort)
meta_actual_list=$(cd "$meta_dir" && find . -mindepth 1 | sed 's|^\./||' | LC_ALL=C sort)
[ "$meta_actual_list" = "$meta_expected_list" ] ||
  die "Unexpected files in release metadata directory (expected: SHA256SUMS.txt, $upgrade_name, $api_diff_name, $api_sigs_name; got: $(tr '\n' ' ' <<< "$meta_actual_list"))."
for f in SHA256SUMS.txt "$upgrade_name" "$api_diff_name" "$api_sigs_name"; do
  [ -f "$meta_dir/$f" ] && [ ! -L "$meta_dir/$f" ] ||
    die "Release metadata $f is not a regular non-symlink file."
done

meta_sums="$meta_dir/SHA256SUMS.txt"
got_meta_manifest=$(sha256_of "$meta_sums")
[ "$got_meta_manifest" = "$meta_manifest" ] ||
  die "Release metadata SHA256SUMS.txt digest mismatch: got $got_meta_manifest, expected $meta_manifest."
expected_meta_sums=$(printf '%s  %s\n%s  %s\n%s  %s\n' \
  "$upgrade_sha" "$upgrade_name" \
  "$api_diff_sha" "$api_diff_name" \
  "$api_sigs_sha" "$api_sigs_name")
if ! printf '%s\n' "$expected_meta_sums" | cmp -s "$meta_sums" -; then
  die "Release metadata SHA256SUMS.txt contents did not match the expected sorted entries."
fi
for pair in "$upgrade_sha:$upgrade_name" "$api_diff_sha:$api_diff_name" "$api_sigs_sha:$api_sigs_name"; do
  want_sha=${pair%%:*}
  name=${pair#*:}
  got=$(sha256_of "$meta_dir/$name")
  [ "$got" = "$want_sha" ] ||
    die "$name digest mismatch: got $got, expected $want_sha."
done
(cd "$meta_dir" && sha256_check SHA256SUMS.txt) || die "Release metadata checksum check failed."

upgrade_size=$(file_size "$meta_dir/$upgrade_name")
[ "$upgrade_size" -gt 0 ] || die "$upgrade_name is empty."
[ "$upgrade_size" -le 4096 ] || die "$upgrade_name is $upgrade_size bytes; limit is 4096 bytes."
LC_ALL=C tr -d '\000' < "$meta_dir/$upgrade_name" | cmp -s - "$meta_dir/$upgrade_name" ||
  die "$upgrade_name contains NUL bytes."

rm -rf "$out_dir"
mkdir -p "$out_dir"
linux_archive="blood-${version}-linux-x86_64.tar.gz"
linux_arm64_archive="blood-${version}-linux-arm64.tar.gz"
macos_archive="blood-${version}-macos-arm64.tar.gz"
cp "$linux_dir/$linux_archive" "$out_dir/$linux_archive"
if [ "$include_linux_arm64" = true ]; then
  cp "$linux_arm64_dir/$linux_arm64_archive" "$out_dir/$linux_arm64_archive"
fi
cp "$macos_dir/$macos_archive" "$out_dir/$macos_archive"
if [ "$include_windows" = true ]; then
  windows_archive="blood-${version}-windows-x86_64.zip"
  cp "$windows_dir/$windows_archive" "$out_dir/$windows_archive"
fi
cp "$meta_dir/$upgrade_name" "$out_dir/$upgrade_name"
cp "$meta_dir/$api_diff_name" "$out_dir/$api_diff_name"
cp "$meta_dir/$api_sigs_name" "$out_dir/$api_sigs_name"
{
  printf '%s  %s\n' "$linux_sha" "$linux_archive"
  if [ "$include_linux_arm64" = true ]; then
    printf '%s  %s\n' "$linux_arm64_sha" "$linux_arm64_archive"
  fi
  printf '%s  %s\n' "$macos_sha" "$macos_archive"
  if [ "$include_windows" = true ]; then
    printf '%s  %s\n' "$windows_sha" "$windows_archive"
  fi
  printf '%s  %s\n' "$upgrade_sha" "$upgrade_name"
  printf '%s  %s\n' "$api_diff_sha" "$api_diff_name"
  printf '%s  %s\n' "$api_sigs_sha" "$api_sigs_name"
} > "$out_dir/SHA256SUMS.txt"
(cd "$out_dir" && sha256_check SHA256SUMS.txt) || die "Combined checksum check failed."

combined_digest=$(sha256_of "$out_dir/SHA256SUMS.txt")
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "combined_digest=$combined_digest" >> "$GITHUB_OUTPUT"
fi
echo "combined SHA256SUMS.txt ($combined_digest):"
cat "$out_dir/SHA256SUMS.txt"
