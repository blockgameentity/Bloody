#!/bin/sh
# Run outside the source tree, with neither a prior checkout nor a private std proof.
# A valid compiler and sysroot can still take seconds to re-certify after a lossy archive.
set -eu
blood=${1:?usage: check-packaged-std.sh /absolute/path/to/extracted/blood}
case "$blood" in /*) ;; *) exit 2 ;; esac
work=$(mktemp -d "${TMPDIR:-/tmp}/blood-proof.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/app" "$work/home"
printf '%s\n' 'Package { name: "probe" }' >"$work/app/package.blood"
printf '%s\n' 'namespace probe;' 'fn size(text: str) -> u64 { text.len() }' >"$work/app/main.blood"
if ! (cd "$work/app" && env -i PATH="$PATH" HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" \
    BLOOD_QUERY_PROFILE=1 "$blood" --db "$work/db" check) >"$work/profile" 2>&1; then
    cat "$work/profile" >&2
    exit 1
fi
if grep -q '^certify std=' "$work/profile" ||
   ! grep -Eq '^proofs prefix=[1-9][0-9]* ' "$work/profile" ||
   ! grep -Eq '^query files=.* completed=[1-9][0-9]* .* refused=0 blocked=0$' "$work/profile"; then
    cat "$work/profile" >&2
    printf '%s\n' 'packaged std: expected a fresh check using the bundled proof without recertifying' >&2
    exit 1
fi
grep '^proofs prefix=' "$work/profile"
test_rc=0
(cd "$work/app" && env -i PATH="$PATH" HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" \
    "$blood" --db "$work/db" test --list .) >"$work/tests" 2>&1 || test_rc=$?
if grep -Eq '^(skipped )?(std|bind|cli|ws)\.' "$work/tests"; then
    cat "$work/tests" >&2
    printf '%s\n' 'packaged std: test --list leaked a std-store test' >&2
    exit 1
fi
if [ "$test_rc" -ne 2 ] ||
   ! grep -Fqx 'refused : no matching tests' "$work/tests" ||
   ! grep -Fqx 'listed=0 picked=0 executed=0 passed=0 failed=0 skipped=0 refused=1' "$work/tests"; then
    cat "$work/tests" >&2
    printf '%s\n' "packaged std: expected test --list . to refuse with an empty listing (exit 2, got $test_rc)" >&2
    exit 1
fi
