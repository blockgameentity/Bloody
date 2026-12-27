#!/bin/sh
# Self-contained offline tests for tools/install/install.sh (POSIX sh).
set -eu
unset BLOOD_VERSION BLOOD_TOOLCHAIN_REPO BLOOD_RELEASE_REPO BLOOD_HOME

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
INSTALLER="$SCRIPT_DIR/install.sh"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/blood-install-test.XXXXXX")
cleanup() {
  [ -n "$tmp" ] || return 0
  find -P "$tmp" -type d -exec chmod u+w {} + 2>/dev/null || :
  rm -rf "$tmp"
}
trap cleanup EXIT
tmp_phys=$(CDPATH='' cd -P -- "$tmp" && pwd -P)
tmp=$tmp_phys
tmp_re=$(printf '%s\n' "$tmp" | sed 's/\\/\\\\/g; s/[.[*^$]/\\&/g')
TMPDIR=$tmp; export TMPDIR

host_platform=$(uname -sm)
case "$host_platform" in
  "Darwin arm64") host=macos-arm64 ;;
  "Linux x86_64") host=linux-x86_64 ;;
  "Linux aarch64") host=linux-arm64 ;;
  *) echo "skip: unsupported host $host_platform"; exit 0 ;;
esac

sha_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  else shasum -a 256 "$1" | awk '{print $1}'; fi
}

# Write an executable fake curl at $1 that parses -o and the URL, then runs the body from stdin.
# Pass --log-args as $2 to append raw argv (one per line, ending with ---) to $TEST_LOG first.
write_fake_curl() {
  {
    printf '#!/bin/sh\n'
    if [ "${2:-}" = "--log-args" ]; then
      cat <<'CURL_LOG'
for a in "$@"; do
  printf '%s\n' "$a"
done >> "$TEST_LOG"
printf '%s\n' '---' >> "$TEST_LOG"
CURL_LOG
    fi
    cat <<'CURL_ARGS'
out=""
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift 2 ;;
    -w|--proto|--connect-timeout|--max-time|--retry|--retry-delay|--max-redirs) shift 2 ;;
    http://*|https://*) url=$1; shift ;;
    *) shift ;;
  esac
done
CURL_ARGS
    cat
  } > "$1"
  chmod +x "$1"
}

# Build valid payload tarball (0.0.99 with blood-dev)
mkdir -p "$tmp/p99/std-store"
printf '#!/bin/sh\necho "blood 0.0.99"\n' > "$tmp/p99/blood"
printf '#!/bin/sh\necho "blood-dev 0.0.99"\n' > "$tmp/p99/blood-dev"
printf 'k2\n' > "$tmp/p99/std-store/sysroot.k2"
chmod +x "$tmp/p99/blood" "$tmp/p99/blood-dev"
arch99="$tmp/blood-0.0.99-$host.tar.gz"
tar -czf "$arch99" -C "$tmp/p99" blood blood-dev std-store
sha99=$(sha_of "$arch99")

# Build second payload tarball (0.0.100 without blood-dev)
mkdir -p "$tmp/p100/std-store"
printf '#!/bin/sh\necho "blood 0.0.100"\n' > "$tmp/p100/blood"
printf 'k2\n' > "$tmp/p100/std-store/sysroot.k2"
chmod +x "$tmp/p100/blood"
arch100="$tmp/blood-0.0.100-$host.tar.gz"
tar -czf "$arch100" -C "$tmp/p100" blood std-store
sha100=$(sha_of "$arch100")

printf '%s  blood-0.0.99-%s.tar.gz\n%s  blood-0.0.100-%s.tar.gz\n' "$sha99" "$host" "$sha100" "$host" > "$tmp/SHA256SUMS.txt"

fake_home="$tmp/home"
mkdir -p "$fake_home/.local/bin"
printf '#!/bin/sh\necho GUARD\nexit 77\n' > "$fake_home/.local/bin/blood"
chmod +x "$fake_home/.local/bin/blood"

# 1. Tampered checksum fails closed before creating toolchains dir
printf '0000000000000000000000000000000000000000000000000000000000000000  blood-0.0.99-%s.tar.gz\n' "$host" > "$tmp/BADSUMS.txt"
if HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --archive "$arch99" --checksums "$tmp/BADSUMS.txt" >/dev/null 2>&1; then
  echo "FAIL: tampered checksum succeeded" >&2; exit 1
fi
[ ! -e "$fake_home/.blood/toolchains/v0.0.99" ] || { echo "FAIL: left target on bad checksum" >&2; exit 1; }

# 2. Conflicting checksum fails closed and leaves no target
printf '%s  blood-0.0.99-%s.tar.gz\n%s  blood-0.0.99-%s.tar.gz\n' "$sha99" "$host" "1111111111111111111111111111111111111111111111111111111111111111" "$host" > "$tmp/CONFLICT.txt"
if HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --archive "$arch99" --checksums "$tmp/CONFLICT.txt" >/dev/null 2>&1; then
  echo "FAIL: conflicting checksum succeeded" >&2; exit 1
fi
[ ! -e "$fake_home/.blood/toolchains/v0.0.99" ] || { echo "FAIL: left target on conflicting checksum" >&2; exit 1; }

# 3. Valid install succeeds, creates symlinks, and preserves non-symlink ~/.local/bin/blood
out=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt")
[ -x "$fake_home/.blood/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing blood binary" >&2; exit 1; }
[ "$(readlink "$fake_home/.blood/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: bad default link" >&2; exit 1; }
[ "$(readlink "$fake_home/.blood/bin/blood")" = "../default/blood" ] || { echo "FAIL: bad bin/blood link" >&2; exit 1; }
[ "$(readlink "$fake_home/.blood/bin/blood-dev")" = "../default/blood-dev" ] || { echo "FAIL: bad bin/blood-dev link" >&2; exit 1; }
[ -f "$fake_home/.local/bin/blood" ] && [ ! -L "$fake_home/.local/bin/blood" ] || { echo "FAIL: overwrote existing blood binary" >&2; exit 1; }
grep -q "GUARD" "$fake_home/.local/bin/blood" || { echo "FAIL: modified existing blood binary content" >&2; exit 1; }
printf '%s\n' "$out" | grep -q "already exists and may shadow" || { echo "FAIL: missing existing blood binary notice" >&2; exit 1; }
! printf '%s\n' "$out" | grep -q "blood\.real" || { echo "FAIL: unexpected blood.real hint" >&2; exit 1; }

# 4. Idempotent rerun leaves no stray link inside toolchains/v0.0.99
out2=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt")
printf '%s\n' "$out2" | grep -q "already installed" || { echo "FAIL: not idempotent" >&2; exit 1; }
[ ! -e "$fake_home/.blood/toolchains/v0.0.99/link" ] && [ ! -L "$fake_home/.blood/toolchains/v0.0.99/link" ] || { echo "FAIL: stray link in v0.0.99" >&2; exit 1; }

# 5. Upgrading 0.0.99 -> 0.0.100 (without blood-dev) swaps default, drops stale blood-dev, leaves no stray link
HOME="$fake_home" sh "$INSTALLER" --version 0.0.100 --archive "$arch100" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
[ "$(readlink "$fake_home/.blood/default")" = "toolchains/v0.0.100" ] || { echo "FAIL: default did not switch to 0.0.100" >&2; exit 1; }
[ ! -e "$fake_home/.blood/toolchains/v0.0.99/link" ] && [ ! -L "$fake_home/.blood/toolchains/v0.0.99/link" ] || { echo "FAIL: stray link in v0.0.99 after upgrade" >&2; exit 1; }
[ ! -e "$fake_home/.blood/bin/blood-dev" ] && [ ! -L "$fake_home/.blood/bin/blood-dev" ] || { echo "FAIL: stale blood-dev shim remained" >&2; exit 1; }

# 6. --no-default installs without touching default
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --root "$tmp/custom" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --no-default >/dev/null
[ -x "$tmp/custom/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing custom install" >&2; exit 1; }
[ ! -e "$tmp/custom/default" ] || { echo "FAIL: --no-default created default link" >&2; exit 1; }

# 7. BLOOD_HOME=$HOME/.local refuses to overwrite existing non-symlink blood binary
if HOME="$fake_home" BLOOD_HOME="$fake_home/.local" sh "$INSTALLER" --version 0.0.99 --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null 2>&1; then
  echo "FAIL: overwrote non-symlink blood binary when BLOOD_HOME=~/.local" >&2; exit 1
fi
[ -f "$fake_home/.local/bin/blood" ] && [ ! -L "$fake_home/.local/bin/blood" ] && grep -q "GUARD" "$fake_home/.local/bin/blood" || { echo "FAIL: existing blood binary damaged" >&2; exit 1; }

# 8. Invalid version rejected
if HOME="$fake_home" sh "$INSTALLER" --version "../evil" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null 2>&1; then
  echo "FAIL: invalid version succeeded" >&2; exit 1
fi

# 9. Symlinked blood entry in archive is rejected with explicit diagnostic
mkdir -p "$tmp/sym/std-store"
ln -s /bin/sh "$tmp/sym/blood"
printf 'k2\n' > "$tmp/sym/std-store/sysroot.k2"
arch_sym="$tmp/blood-0.0.97-$host.tar.gz"
tar -czf "$arch_sym" -C "$tmp/sym" blood std-store
printf '%s  blood-0.0.97-%s.tar.gz\n' "$(sha_of "$arch_sym")" "$host" > "$tmp/SYMSUMS.txt"
sym_err=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.97 --archive "$arch_sym" --checksums "$tmp/SYMSUMS.txt" 2>&1 || true)
printf '%s\n' "$sym_err" | grep -q "unsafe non-regular entry" || { echo "FAIL: symlinked archive not rejected properly: $sym_err" >&2; exit 1; }
[ ! -e "$fake_home/.blood/toolchains/v0.0.97" ] || { echo "FAIL: left target on symlink archive" >&2; exit 1; }

# 10. Traversal archive (verified with tar -tzf) is rejected with explicit diagnostic
mkdir -p "$tmp/evil/sub/std-store"
printf '#!/bin/sh\necho ok\n' > "$tmp/evil/sub/blood"
printf 'k2\n' > "$tmp/evil/sub/std-store/sysroot.k2"
printf 'escape\n' > "$tmp/evil/outside"
arch_evil="$tmp/blood-0.0.96-$host.tar.gz"
tar -Pczf "$arch_evil" -C "$tmp/evil/sub" blood std-store ../outside
tar -tzf "$arch_evil" | grep -q '\.\./outside' || { echo "FAIL: fixture did not contain ../outside" >&2; exit 1; }
printf '%s  blood-0.0.96-%s.tar.gz\n' "$(sha_of "$arch_evil")" "$host" > "$tmp/EVILSUMS.txt"
evil_err=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.96 --archive "$arch_evil" --checksums "$tmp/EVILSUMS.txt" 2>&1 || true)
printf '%s\n' "$evil_err" | grep -q "unsafe parent traversal" || { echo "FAIL: traversal archive not rejected properly: $evil_err" >&2; exit 1; }
[ ! -e "$fake_home/.blood/toolchains/v0.0.96" ] || { echo "FAIL: left target on traversal archive" >&2; exit 1; }

# 11. Different --repo replaces existing installation and updates .source-repo atomically
out_prov=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --repo example-org/mirror --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt")
printf '%s\n' "$out_prov" | grep -q "Installed blood 0.0.99" || { echo "FAIL: did not reinstall on repo mismatch: $out_prov" >&2; exit 1; }
[ "$(cat "$fake_home/.blood/toolchains/v0.0.99/.source-repo")" = "example-org/mirror" ] || { echo "FAIL: bad .source-repo" >&2; exit 1; }

# 12. latest resolution uses GitHub web redirect first without hitting api.github.com
mkdir -p "$tmp/bin12" "$tmp/p17/std-store"
printf '#!/bin/sh\necho "blood 0.0.17"\n' > "$tmp/p17/blood"
printf 'k2\n' > "$tmp/p17/std-store/sysroot.k2"
chmod +x "$tmp/p17/blood"
arch17="$tmp/blood-0.0.17-$host.tar.gz"
tar -czf "$arch17" -C "$tmp/p17" blood std-store
printf '%s  blood-0.0.17-%s.tar.gz\n' "$(sha_of "$arch17")" "$host" > "$tmp/SUMS17.txt"
write_fake_curl "$tmp/bin12/curl" <<'CURL12'
case "$url" in
  https://github.com/example-org/blood/releases/latest)
    printf 'https://github.com/example-org/blood/releases/tag/v0.0.17?ref=test'
    ;;
  https://api.github.com/*)
    printf 'api-called\n' > "$TEST_LOG"
    exit 22
    ;;
  */releases/download/v0.0.17/SHA256SUMS.txt)
    cp "$TEST_SUMS" "$out"
    ;;
  */releases/download/v0.0.17/blood-0.0.17-*.tar.gz)
    cp "$TEST_ARCH" "$out"
    ;;
  *)
    echo "unexpected url: $url" >&2
    exit 1
    ;;
esac
CURL12
rm -f "$tmp/api12.log"
PATH="$tmp/bin12:$PATH" TEST_LOG="$tmp/api12.log" TEST_SUMS="$tmp/SUMS17.txt" TEST_ARCH="$arch17" \
  HOME="$fake_home" sh "$INSTALLER" --repo example-org/blood --root "$tmp/r12" >/dev/null
[ ! -e "$tmp/api12.log" ] || { echo "FAIL: redirect resolution still hit api.github.com" >&2; exit 1; }
[ -x "$tmp/r12/toolchains/v0.0.17/blood" ] || { echo "FAIL: did not install v0.0.17 via redirect" >&2; exit 1; }

# 13. Non-tag redirect falls back to API JSON and picks the first tag_name (non-greedy)
mkdir -p "$tmp/bin13"
write_fake_curl "$tmp/bin13/curl" <<'CURL13'
case "$url" in
  https://github.com/example-org/blood/releases/latest)
    printf 'https://github.com/example-org/blood/releases'
    ;;
  https://api.github.com/repos/example-org/blood/releases/latest)
    printf '{"id":1,"tag_name":"v0.0.17","body":"example \\"tag_name\\":\\"v9.9.9\\" and more","extra":{"tag_name":"v9.9.9"},"draft":false}'
    ;;
  */releases/download/v0.0.17/SHA256SUMS.txt)
    cp "$TEST_SUMS" "$out"
    ;;
  */releases/download/v0.0.17/blood-0.0.17-*.tar.gz)
    cp "$TEST_ARCH" "$out"
    ;;
  *)
    echo "unexpected url: $url" >&2
    exit 1
    ;;
esac
CURL13
PATH="$tmp/bin13:$PATH" TEST_SUMS="$tmp/SUMS17.txt" TEST_ARCH="$arch17" \
  HOME="$fake_home" sh "$INSTALLER" --repo example-org/blood --root "$tmp/r13" >/dev/null
[ -x "$tmp/r13/toolchains/v0.0.17/blood" ] || { echo "FAIL: API fallback did not parse first tag_name" >&2; exit 1; }

# 14. Failed API fallback preserves curl stderr instead of hiding it
mkdir -p "$tmp/bin14"
cat > "$tmp/bin14/curl" <<'CURL14'
#!/bin/sh
url=""
for a in "$@"; do
  case "$a" in http://*|https://*) url=$a ;; esac
done
case "$url" in
  https://api.github.com/*)
    echo "curl: (22) The requested URL returned error: 403" >&2
    exit 22
    ;;
  *)
    exit 22
    ;;
esac
CURL14
cat > "$tmp/bin14/gh" <<'GH14'
#!/bin/sh
exit 1
GH14
chmod +x "$tmp/bin14/curl" "$tmp/bin14/gh"
err14=$(PATH="$tmp/bin14:$PATH" HOME="$fake_home" sh "$INSTALLER" --repo example-org/blood --root "$tmp/r14" 2>&1 || true)
printf '%s\n' "$err14" | grep -q "returned error: 403" || { echo "FAIL: curl stderr was swallowed: $err14" >&2; exit 1; }

# 15. SIGINT during lock wait exits 130, stops executing, and cleans up staging/temp files
mkdir -p "$tmp/bin15" "$tmp/tmp15" "$tmp/r15/toolchains/.install-0.0.99.lock.d"
cat > "$tmp/bin15/sleep" <<'SLEEP15'
#!/bin/sh
kill -INT "$PPID"
exit 0
SLEEP15
chmod +x "$tmp/bin15/sleep"
rc15=0
PATH="$tmp/bin15:$PATH" TMPDIR="$tmp/tmp15" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r15" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null 2>&1 || rc15=$?
[ "$rc15" -eq 130 ] || { echo "FAIL: expected exit 130 on SIGINT, got $rc15" >&2; exit 1; }
[ ! -e "$tmp/r15/toolchains/v0.0.99" ] || { echo "FAIL: continued installing after SIGINT" >&2; exit 1; }
[ -d "$tmp/r15/toolchains/.install-0.0.99.lock.d" ] || { echo "FAIL: removed lock it did not own" >&2; exit 1; }
leftover=$(find "$tmp/r15/toolchains" -name '.stage-*' && find "$tmp/tmp15" \( -name 'blood-tar*' -o -name 'blood-install*' \))
[ -z "$leftover" ] || { echo "FAIL: left temp/staging files after SIGINT: $leftover" >&2; exit 1; }

# 16. SIGTERM during download exits 143 and cleans up dl_tmp blood-install.*
mkdir -p "$tmp/bin16" "$tmp/tmp16"
cat > "$tmp/bin16/curl" <<'CURL16'
#!/bin/sh
kill -TERM "$PPID"
exit 1
CURL16
cat > "$tmp/bin16/gh" <<'GH16'
#!/bin/sh
exit 1
GH16
chmod +x "$tmp/bin16/curl" "$tmp/bin16/gh"
rc16=0
PATH="$tmp/bin16:$PATH" TMPDIR="$tmp/tmp16" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --repo example-org/blood --root "$tmp/r16" >/dev/null 2>&1 || rc16=$?
[ "$rc16" -eq 143 ] || { echo "FAIL: expected exit 143 on SIGTERM, got $rc16" >&2; exit 1; }
[ ! -e "$tmp/r16/toolchains/v0.0.99" ] || { echo "FAIL: continued installing after SIGTERM" >&2; exit 1; }
leftover16=$(find "$tmp/tmp16" -name 'blood-install*')
[ -z "$leftover16" ] || { echo "FAIL: left download temp files after SIGTERM: $leftover16" >&2; exit 1; }

# 17. HTTP 302-to-404 where curl -f prints url_effective and exits 22 falls back to API
mkdir -p "$tmp/bin17"
write_fake_curl "$tmp/bin17/curl" <<'CURL17'
case "$url" in
  https://github.com/example-org/blood/releases/latest)
    printf 'https://github.com/example-org/blood/releases/tag/v0.0.17'
    exit 22
    ;;
  https://api.github.com/repos/example-org/blood/releases/latest)
    printf '{"tag_name":"v0.0.99"}'
    ;;
  */releases/download/v0.0.99/SHA256SUMS.txt)
    cp "$TEST_SUMS" "$out"
    ;;
  */releases/download/v0.0.99/blood-0.0.99-*.tar.gz)
    cp "$TEST_ARCH" "$out"
    ;;
  *)
    echo "unexpected url: $url" >&2
    exit 1
    ;;
esac
CURL17
PATH="$tmp/bin17:$PATH" TEST_SUMS="$tmp/SHA256SUMS.txt" TEST_ARCH="$arch99" \
  HOME="$fake_home" sh "$INSTALLER" --repo example-org/blood --root "$tmp/r17" >/dev/null
[ -x "$tmp/r17/toolchains/v0.0.99/blood" ] || { echo "FAIL: did not fall back to API after curl 22" >&2; exit 1; }
[ ! -e "$tmp/r17/toolchains/v0.0.17" ] || { echo "FAIL: installed bad tag from failed redirect" >&2; exit 1; }

# 18. Reject --root / (and slash/dot/canonical aliases) and BLOOD_HOME=/ aliases before touching archive
for bad_root in / // /// /. /./ /.///./ /.. //.. /../ /usr/.. //usr/.. /usr/../ /usr/bin/../.. //usr/bin/../..; do
  rc18=0
  err18=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$bad_root" 2>&1) || rc18=$?
  [ "$rc18" -ne 0 ] || { echo "FAIL: accepted --root $bad_root with exit 0" >&2; exit 1; }
  printf '%s\n' "$err18" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for --root $bad_root: $err18" >&2; exit 1; }
done
for bad_rel in . ./ ./. ..; do
  rc18r=0
  err18r=$(cd / && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$bad_rel" 2>&1) || rc18r=$?
  [ "$rc18r" -ne 0 ] || { echo "FAIL: accepted --root $bad_rel from /" >&2; exit 1; }
  printf '%s\n' "$err18r" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for --root $bad_rel from /: $err18r" >&2; exit 1; }
done
rc18u=0
err18u=$(cd /usr && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root .. 2>&1) || rc18u=$?
[ "$rc18u" -ne 0 ] || { echo "FAIL: accepted --root .. from /usr" >&2; exit 1; }
printf '%s\n' "$err18u" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for --root .. from /usr: $err18u" >&2; exit 1; }
for bad_env in / /./ /usr/..; do
  rc18e=0
  err18e=$(HOME="$fake_home" BLOOD_HOME="$bad_env" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" 2>&1) || rc18e=$?
  [ "$rc18e" -ne 0 ] || { echo "FAIL: accepted BLOOD_HOME=$bad_env with exit 0" >&2; exit 1; }
  printf '%s\n' "$err18e" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for BLOOD_HOME=$bad_env: $err18e" >&2; exit 1; }
done
for bad_rel_ds in . ./ ..; do
  rc18d=0
  err18d=$(cd // && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$bad_rel_ds" 2>&1) || rc18d=$?
  [ "$rc18d" -ne 0 ] || { echo "FAIL: accepted --root $bad_rel_ds from //" >&2; exit 1; }
  printf '%s\n' "$err18d" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for --root $bad_rel_ds from //: $err18d" >&2; exit 1; }
done
rc18du=0
err18du=$(cd //usr && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root .. 2>&1) || rc18du=$?
[ "$rc18du" -ne 0 ] || { echo "FAIL: accepted --root .. from //usr" >&2; exit 1; }
printf '%s\n' "$err18du" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for --root .. from //usr: $err18du" >&2; exit 1; }
for miss_root in "$tmp/no-such-blood-dir/.." "/$tmp/no-such-blood-dir/.." "$tmp/no-such-blood-dir/../foo"; do
  rc18m=0
  err18m=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$miss_root" 2>&1) || rc18m=$?
  [ "$rc18m" -ne 0 ] || { echo "FAIL: accepted missing parent root $miss_root" >&2; exit 1; }
  printf '%s\n' "$err18m" | grep -q "toolchain root parent does not exist" || { echo "FAIL: wrong missing-parent error for $miss_root: $err18m" >&2; exit 1; }
done
nl_root=$(printf '%s\n%s' "$tmp/a" "b")
rc18n=0
err18n=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$nl_root" 2>&1) || rc18n=$?
[ "$rc18n" -ne 0 ] || { echo "FAIL: accepted newline in --root" >&2; exit 1; }
printf '%s\n' "$err18n" | grep -q "must not contain a newline" || { echo "FAIL: wrong newline error: $err18n" >&2; exit 1; }
ln -s /usr "$tmp/usr-link"
rc18l=0
err18l=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$tmp/usr-link/.." 2>&1) || rc18l=$?
[ "$rc18l" -ne 0 ] || { echo "FAIL: accepted usr-link/.. resolving to /" >&2; exit 1; }
printf '%s\n' "$err18l" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for usr-link/..: $err18l" >&2; exit 1; }

# 19. Trailing slashes and /. on --root are stripped (normalized output and symlink aliases rejected)
out19=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root "$tmp/r19///")
printf '%s\n' "$out19" | grep -qF "Installed blood 0.0.99 to $tmp/r19/toolchains/v0.0.99" || { echo "FAIL: unnormalized install path: $out19" >&2; exit 1; }
printf '%s\n' "$out19" | grep -qF "Set default toolchain to 0.0.99 ($tmp/r19/bin/blood)" || { echo "FAIL: unnormalized default path: $out19" >&2; exit 1; }
mkdir -p "$tmp/r19/sub/a" "$tmp/r19/sub/b"
ln -s "$tmp/r19" "$tmp/r19-link"
ln -s / "$tmp/root-link"
ln -s "$tmp/root-link" "$tmp/chain-link"
for rl_root in "$tmp/root-link/.." "$tmp/root-link/usr/../.." "$tmp/chain-link/.."; do
  rc19r=0
  err19r=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$rl_root" 2>&1) || rc19r=$?
  [ "$rc19r" -ne 0 ] || { echo "FAIL: accepted root-link alias $rl_root" >&2; exit 1; }
  printf '%s\n' "$err19r" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong root-link error for $rl_root: $err19r" >&2; exit 1; }
done
ln -s "$tmp/does-not-exist" "$tmp/dangling-link"
for sym_root in "$tmp/r19-link" "$tmp/r19-link///" "$tmp/r19-link/." "$tmp/r19-link/././/" "$tmp/r19-link/sub/.." "$tmp/r19-link/sub/./.." "$tmp/r19-link/sub/a/../.." "$tmp/r19-link/sub/a/../b/../.." "$tmp/root-link/." "$tmp/dangling-link/."; do
  rc19=0
  err19=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$sym_root" 2>&1) || rc19=$?
  [ "$rc19" -ne 0 ] || { echo "FAIL: accepted symlinked root $sym_root" >&2; exit 1; }
  printf '%s\n' "$err19" | grep -q "must be a directory, not a symlink" || { echo "FAIL: wrong symlink error for $sym_root: $err19" >&2; exit 1; }
done

# 20. Legitimate relative, trailing /., and nonexistent install roots still work
mkdir -p "$tmp/rel-base/existing"
(cd "$tmp/rel-base" && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root ./existing/. >/dev/null)
[ -x "$tmp/rel-base/existing/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for ./existing/." >&2; exit 1; }
(cd "$tmp/rel-base" && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root nested/new-root >/dev/null)
[ -x "$tmp/rel-base/nested/new-root/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for relative nonexistent root" >&2; exit 1; }
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root "$tmp/r19/../r20-sib" >/dev/null
[ -x "$tmp/r20-sib/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for sibling .. root" >&2; exit 1; }
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root "$tmp/r19/../new-a/new-b" >/dev/null
[ -x "$tmp/new-a/new-b/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for multi-level .. root" >&2; exit 1; }
(cd "$tmp/rel-base/existing" && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root ../out/blood >/dev/null)
[ -x "$tmp/rel-base/out/blood/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for ../out/blood" >&2; exit 1; }
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root "$tmp/v1..v2/blood" >/dev/null
[ -x "$tmp/v1..v2/blood/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for literal .. in dir name" >&2; exit 1; }

# 21. Symlinked component popped by .. stops lexical unwind (physical target wins)
mkdir -p "$tmp/phys-t1" "$tmp/phys-t2/child"
ln -s "$tmp/phys-t1" "$tmp/phys-a"
ln -s "$tmp/phys-t2/child" "$tmp/phys-t1/b"
ln -s /usr "$tmp/phys-t1/usr-link"
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root "$tmp/phys-a/b/.." >/dev/null
[ -x "$tmp/phys-t2/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for phys-a/b/.." >&2; exit 1; }
rc21=0
err21=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root "$tmp/phys-a/usr-link/.." 2>&1) || rc21=$?
[ "$rc21" -ne 0 ] || { echo "FAIL: accepted phys-a/usr-link/.." >&2; exit 1; }
printf '%s\n' "$err21" | grep -q "toolchain root must not be '/'" || { echo "FAIL: wrong error for phys-a/usr-link/..: $err21" >&2; exit 1; }

# 22. Leading-dash relative roots (-, -/., -local) work even with OLDPWD=/; -link/. is still rejected
mkdir -p "$tmp/dash-base" "$tmp/dash-base/target"
ln -s "$tmp/dash-base/target" "$tmp/dash-base/-link"
(cd "$tmp/dash-base" && mkdir -p -- ./- && OLDPWD=/ HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root - >/dev/null)
[ -x "$tmp/dash-base/-/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for --root -" >&2; exit 1; }
(cd "$tmp/dash-base" && rm -rf -- ./- && mkdir -p -- ./- && OLDPWD=/ HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root -/. >/dev/null)
[ -x "$tmp/dash-base/-/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for --root -/." >&2; exit 1; }
(cd "$tmp/dash-base" && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --root -local >/dev/null)
[ -x "$tmp/dash-base/-local/toolchains/v0.0.99/blood" ] || { echo "FAIL: missing install for --root -local" >&2; exit 1; }
rc22=0
err22=$(cd "$tmp/dash-base" && HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --no-default --archive "$tmp/no-such.tar.gz" --checksums "$tmp/no-such.sums" --root -link/. 2>&1) || rc22=$?
[ "$rc22" -ne 0 ] || { echo "FAIL: accepted --root -link/." >&2; exit 1; }
printf '%s\n' "$err22" | grep -q "must be a directory, not a symlink" || { echo "FAIL: wrong error for --root -link/.: $err22" >&2; exit 1; }

# 23. Successful install writes .archive-sha256 receipt and .source-repo (including --no-default)
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --repo example-org/mirror --root "$tmp/r23" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" --no-default >/dev/null
r23_dir="$tmp/r23/toolchains/v0.0.99"
[ -f "$r23_dir/.archive-sha256" ] && [ ! -L "$r23_dir/.archive-sha256" ] || { echo "FAIL: missing regular .archive-sha256" >&2; exit 1; }
[ "$(cat "$r23_dir/.archive-sha256")" = "$sha99" ] || { echo "FAIL: bad .archive-sha256: $(cat "$r23_dir/.archive-sha256")" >&2; exit 1; }
[ "$(wc -l < "$r23_dir/.archive-sha256" | tr -d ' ')" = "1" ] || { echo "FAIL: .archive-sha256 must be a single line" >&2; exit 1; }
printf '%s\n' "$sha99" | grep -Eq '^[0-9a-f]{64}$' || { echo "FAIL: expected lowercase 64-hex archive digest: $sha99" >&2; exit 1; }
[ -f "$r23_dir/.source-repo" ] && [ ! -L "$r23_dir/.source-repo" ] || { echo "FAIL: missing regular .source-repo" >&2; exit 1; }
[ "$(cat "$r23_dir/.source-repo")" = "example-org/mirror" ] || { echo "FAIL: bad .source-repo: $(cat "$r23_dir/.source-repo")" >&2; exit 1; }
[ ! -e "$tmp/r23/default" ] || { echo "FAIL: --no-default receipt test created default link" >&2; exit 1; }

# 24. Linux aarch64 maps to canonical linux-arm64 asset name
mkdir -p "$tmp/fake-uname-bin"
cat > "$tmp/fake-uname-bin/uname" <<'UNAME_EOF'
#!/bin/sh
case "$*" in
  -sm) printf 'Linux aarch64\n' ;;
  -s) printf 'Linux\n' ;;
  -m) printf 'aarch64\n' ;;
  *) exec /usr/bin/uname "$@" ;;
esac
UNAME_EOF
chmod +x "$tmp/fake-uname-bin/uname"
mkdir -p "$tmp/arm-fixture"
arch99_arm="$tmp/arm-fixture/blood-0.0.99-linux-arm64.tar.gz"
cp "$arch99" "$arch99_arm"
sha99_arm=$(sha_of "$arch99_arm")
printf '%s  blood-0.0.99-linux-arm64.tar.gz\n' "$sha99_arm" > "$tmp/arm-fixture/SHA256SUMS.txt"
PATH="$tmp/fake-uname-bin:$PATH" HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --root "$tmp/r24" --archive "$arch99_arm" --checksums "$tmp/arm-fixture/SHA256SUMS.txt" >/dev/null
[ -x "$tmp/r24/toolchains/v0.0.99/blood" ] || { echo "FAIL: Linux aarch64 install failed" >&2; exit 1; }
[ "$(cat "$tmp/r24/toolchains/v0.0.99/.archive-sha256")" = "$sha99_arm" ] || { echo "FAIL: Linux aarch64 receipt mismatch" >&2; exit 1; }

# 25. curl_fetch hardens every curl call (-q first, https-only proto, TLS 1.2, max-redirs 5, -- before URL)
mkdir -p "$tmp/bin25"
write_fake_curl "$tmp/bin25/curl" --log-args <<'CURL25'
if [ -n "${TEST_DOWNLOAD_ACLS:-}" ]; then
  case "$url" in
    */releases/download/*) ls -lde "$(dirname "$out")" >> "$TEST_DOWNLOAD_ACLS" ;;
  esac
fi
case "$url" in
  https://github.com/example-org/blood/releases/latest)
    printf 'https://github.com/example-org/blood/releases'
    ;;
  https://api.github.com/repos/example-org/blood/releases/latest)
    printf '{"tag_name":"v0.0.99"}'
    ;;
  */releases/download/v0.0.99/SHA256SUMS.txt)
    cp "$TEST_SUMS" "$out"
    ;;
  */releases/download/v0.0.99/blood-0.0.99-*.tar.gz)
    cp "$TEST_ARCH" "$out"
    ;;
  *)
    echo "unexpected url: $url" >&2
    exit 1
    ;;
esac
CURL25
rm -f "$tmp/curl25.log"
PATH="$tmp/bin25:$PATH" TEST_LOG="$tmp/curl25.log" TEST_SUMS="$tmp/SHA256SUMS.txt" TEST_ARCH="$arch99" \
  HOME="$fake_home" sh "$INSTALLER" --repo example-org/blood --root "$tmp/r25" >/dev/null
[ -x "$tmp/r25/toolchains/v0.0.99/blood" ] || { echo "FAIL: curl_fetch test install failed" >&2; exit 1; }
[ -f "$tmp/curl25.log" ] || { echo "FAIL: curl_fetch test recorded no curl calls" >&2; exit 1; }
awk '
function fail(msg) { printf "FAIL: curl_fetch call %d %s\n", calls + 1, msg > "/dev/stderr"; bad = 1 }
function check(   i, proto, redirs, tls) {
  if (n == 0) return
  if (a[1] != "-q") fail("first arg is not -q: " a[1])
  proto = 0; redirs = 0; tls = 0
  for (i = 1; i <= n; i++) {
    if (a[i] == "--proto" && a[i + 1] == "=https") proto = 1
    if (a[i] == "--tlsv1.2") tls = 1
    if (a[i] == "--max-redirs" && a[i + 1] == "5") redirs = 1
  }
  if (!proto) fail("missing --proto =https")
  if (!tls) fail("missing --tlsv1.2")
  if (!redirs) fail("missing --max-redirs 5")
  if (a[n - 1] != "--") fail("second-to-last arg is not --: " a[n - 1])
  if (a[n] !~ /^https:\/\//) fail("last arg is not an https URL: " a[n])
}
$0 == "---" { check(); calls++; n = 0; next }
{ a[++n] = $0 }
END {
  if (calls != 4) { printf "FAIL: expected 4 curl_fetch calls, got %d\n", calls > "/dev/stderr"; bad = 1 }
  exit bad
}
' "$tmp/curl25.log" || exit 1

# 26. Decompresses .tar.gz once via gzip and cleans up blood-tar* temp files
mkdir -p "$tmp/bin26" "$tmp/tmp26"
real_gzip=$(command -v gzip)
cat > "$tmp/bin26/gzip" <<GZIP26
#!/bin/sh
printf '%s\n' gzip >> "\$TEST_GZIP_LOG"
exec "$real_gzip" "\$@"
GZIP26
chmod +x "$tmp/bin26/gzip"
rc26=0
PATH="$tmp/bin26:$PATH" TMPDIR="$tmp/tmp26" TEST_GZIP_LOG="$tmp/gzip26.log" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r26" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null 2>&1 || rc26=$?
[ "$rc26" -eq 0 ] || { echo "FAIL: gzip-once install failed ($rc26)" >&2; exit 1; }
[ -f "$tmp/gzip26.log" ] || { echo "FAIL: gzip wrapper was not called" >&2; exit 1; }
gzip_calls26=$(wc -l < "$tmp/gzip26.log" | tr -d ' ')
[ "$gzip_calls26" = "1" ] || { echo "FAIL: expected gzip to be called once, got $gzip_calls26" >&2; exit 1; }
[ -x "$tmp/r26/toolchains/v0.0.99/blood" ] || { echo "FAIL: gzip-once missing blood" >&2; exit 1; }
[ -x "$tmp/r26/toolchains/v0.0.99/blood-dev" ] || { echo "FAIL: gzip-once missing blood-dev" >&2; exit 1; }
leftover26=$(find "$tmp/tmp26" \( -name 'blood-tar*' -o -name 'blood-install*' \))
[ -z "$leftover26" ] || { echo "FAIL: left temp files after gzip-once install: $leftover26" >&2; exit 1; }

# 27. Corrupt gzip payload with matching SHA-256 fails closed and cleans up blood-tar*
mkdir -p "$tmp/corrupt27" "$tmp/tmp27"
arch_bad="$tmp/corrupt27/blood-0.0.95-$host.tar.gz"
printf 'not-a-gzip-stream' > "$arch_bad"
printf '%s  blood-0.0.95-%s.tar.gz\n' "$(sha_of "$arch_bad")" "$host" > "$tmp/corrupt27/SHA256SUMS.txt"
rc27=0
err27=$(TMPDIR="$tmp/tmp27" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.95 --no-default --root "$tmp/r27" --archive "$arch_bad" --checksums "$tmp/corrupt27/SHA256SUMS.txt" 2>&1) || rc27=$?
[ "$rc27" -ne 0 ] || { echo "FAIL: corrupt gzip archive succeeded" >&2; exit 1; }
printf '%s\n' "$err27" | grep -q "failed to unpack archive" || { echo "FAIL: missing unpack diagnostic: $err27" >&2; exit 1; }
leftover27=$(find "$tmp/tmp27" \( -name 'blood-tar*' -o -name 'blood-install*' \))
[ -z "$leftover27" ] || { echo "FAIL: left temp files after corrupt gzip: $leftover27" >&2; exit 1; }
[ ! -e "$tmp/r27/toolchains/v0.0.95" ] || { echo "FAIL: left target on corrupt gzip" >&2; exit 1; }

# 28. Staged blood that exits non-zero fails closed before publishing or swapping symlinks
mkdir -p "$tmp/badbin28/std-store"
printf '#!/bin/sh\necho "illegal instruction" >&2\nexit 132\n' > "$tmp/badbin28/blood"
printf 'k2\n' > "$tmp/badbin28/std-store/sysroot.k2"
chmod +x "$tmp/badbin28/blood"
arch28="$tmp/blood-0.0.94-$host.tar.gz"
tar -czf "$arch28" -C "$tmp/badbin28" blood std-store
printf '%s  blood-0.0.94-%s.tar.gz\n' "$(sha_of "$arch28")" "$host" > "$tmp/SUMS28.txt"
HOME="$fake_home" sh "$INSTALLER" --version 0.0.99 --root "$tmp/r28" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
rc28=0
err28=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.94 --root "$tmp/r28" --archive "$arch28" --checksums "$tmp/SUMS28.txt" 2>&1) || rc28=$?
[ "$rc28" -ne 0 ] || { echo "FAIL: crashing staged blood succeeded" >&2; exit 1; }
printf '%s\n' "$err28" | grep -q "failed to run --version (exit 132" || { echo "FAIL: missing smoke exit diagnostic: $err28" >&2; exit 1; }
[ ! -e "$tmp/r28/toolchains/v0.0.94" ] || { echo "FAIL: published crashing toolchain" >&2; exit 1; }
[ "$(readlink "$tmp/r28/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: default symlink changed after smoke failure" >&2; exit 1; }
leftover28=$(find "$tmp/r28/toolchains" -name '.stage-*')
[ -z "$leftover28" ] || { echo "FAIL: left staging dir after smoke failure: $leftover28" >&2; exit 1; }

# 29. Staged blood with unexpected --version output fails closed; smoke check pins BLOOD_TOOLCHAIN=local
mkdir -p "$tmp/empty29/std-store"
printf '#!/bin/sh\nexit 0\n' > "$tmp/empty29/blood"
printf 'k2\n' > "$tmp/empty29/std-store/sysroot.k2"
chmod +x "$tmp/empty29/blood"
arch29_bad="$tmp/blood-0.0.93-$host.tar.gz"
tar -czf "$arch29_bad" -C "$tmp/empty29" blood std-store
printf '%s  blood-0.0.93-%s.tar.gz\n' "$(sha_of "$arch29_bad")" "$host" > "$tmp/SUMS29_BAD.txt"
rc29=0
err29=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.93 --root "$tmp/r28" --archive "$arch29_bad" --checksums "$tmp/SUMS29_BAD.txt" 2>&1) || rc29=$?
[ "$rc29" -ne 0 ] || { echo "FAIL: empty --version output succeeded" >&2; exit 1; }
printf '%s\n' "$err29" | grep -q "unexpected output: <empty>" || { echo "FAIL: missing unexpected output diagnostic: $err29" >&2; exit 1; }
[ "$(readlink "$tmp/r28/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: default symlink changed after empty output" >&2; exit 1; }

mkdir -p "$tmp/wrong29/std-store"
printf '#!/bin/sh\necho "blood 0.0.1"\n' > "$tmp/wrong29/blood"
printf 'k2\n' > "$tmp/wrong29/std-store/sysroot.k2"
chmod +x "$tmp/wrong29/blood"
arch29_wrong="$tmp/blood-0.0.91-$host.tar.gz"
tar -czf "$arch29_wrong" -C "$tmp/wrong29" blood std-store
printf '%s  blood-0.0.91-%s.tar.gz\n' "$(sha_of "$arch29_wrong")" "$host" > "$tmp/SUMS29_WRONG.txt"
rc29w=0
err29w=$(HOME="$fake_home" sh "$INSTALLER" --version 0.0.91 --root "$tmp/r28" --archive "$arch29_wrong" --checksums "$tmp/SUMS29_WRONG.txt" 2>&1) || rc29w=$?
[ "$rc29w" -ne 0 ] || { echo "FAIL: mismatched --version output succeeded" >&2; exit 1; }
printf '%s\n' "$err29w" | grep -q "unexpected output: blood 0.0.1" || { echo "FAIL: missing mismatched output diagnostic: $err29w" >&2; exit 1; }

mkdir -p "$tmp/env29/std-store" "$tmp/reltmp29/ambient-tools"
printf '#!/bin/sh\nexit 77\n' > "$tmp/reltmp29/ambient-tools/smoke-path-probe"
chmod +x "$tmp/reltmp29/ambient-tools/smoke-path-probe"
cat > "$tmp/env29/blood" <<'ENV29'
#!/bin/sh
[ "${BLOOD_TOOLCHAIN:-}" = local ] && [ "${BLOOD_TOOLCHAIN_AUTO:-}" = 0 ] && [ "${BLOOD_CALLS:-}" = off ] || exit 9
[ -z "${BLOOD_HOME:-}" ] && [ -z "${BLOOD_DB:-}" ] && [ -z "${BLOOD_STD_STORE:-}" ] || exit 9
case "$TMPDIR" in /*) ;; *) exit 10 ;; esac
[ "$(pwd -P)" = "$TMPDIR" ] && [ "$HOME" = "$TMPDIR" ] && [ -n "$(find -P "$TMPDIR" -prune -perm 0700 -print)" ] || exit 11
[ -z "${LD_LIBRARY_PATH:-}" ] && [ -z "${XDG_STATE_HOME:-}" ] && [ -z "${BLOOD_PROFILE_STATS_FD:-}" ] || exit 12
if command -v smoke-path-probe >/dev/null 2>&1; then exit 13; fi
echo "harmless loader warning" >&2
echo "blood 0.0.92 (#abc123)"
ENV29
printf 'k2\n' > "$tmp/env29/std-store/sysroot.k2"
chmod +x "$tmp/env29/blood"
arch29_ok="$tmp/blood-0.0.92-$host.tar.gz"
tar -czf "$arch29_ok" -C "$tmp/env29" blood std-store
printf '%s  blood-0.0.92-%s.tar.gz\n' "$(sha_of "$arch29_ok")" "$host" > "$tmp/SUMS29_OK.txt"
(cd "$tmp" && PATH="ambient-tools:$PATH" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}ambient-lib" \
  TMPDIR=reltmp29 XDG_STATE_HOME=relative-state BLOOD_PROFILE_STATS_FD=9 \
  BLOOD_TOOLCHAIN=9.9.9 BLOOD_TOOLCHAIN_AUTO=1 BLOOD_CALLS=on BLOOD_HOME="$tmp/bogus" \
  BLOOD_DB="$tmp/bogus.db" BLOOD_STD_STORE="$tmp/bogus-std" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.92 --root "$tmp/r28" --archive "$arch29_ok" --checksums "$tmp/SUMS29_OK.txt" >/dev/null)
[ "$(readlink "$tmp/r28/default")" = "toolchains/v0.0.92" ] || { echo "FAIL: valid env-isolated smoke install failed" >&2; exit 1; }
[ ! -e "$tmp/r28/toolchains/v0.0.92/.smoke.err" ] || { echo "FAIL: left .smoke.err in published toolchain" >&2; exit 1; }

# 30. Leftover compiler flock file (.install-<ver>.lock) does not block install.sh; non-dir .lock.d fails fast
mkdir -p "$tmp/r30/toolchains" "$tmp/bin30"
: > "$tmp/r30/toolchains/.install-0.0.99.lock"
cat > "$tmp/bin30/sleep" <<'SLEEP30'
#!/bin/sh
echo "FAIL: sleep should not be called" >&2
exit 99
SLEEP30
chmod +x "$tmp/bin30/sleep"
PATH="$tmp/bin30:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r30" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
[ -x "$tmp/r30/toolchains/v0.0.99/blood" ] || { echo "FAIL: blocked by leftover .install-0.0.99.lock file" >&2; exit 1; }
[ -f "$tmp/r30/toolchains/.install-0.0.99.lock" ] && [ ! -L "$tmp/r30/toolchains/.install-0.0.99.lock" ] || { echo "FAIL: disturbed compiler flock file" >&2; exit 1; }
[ ! -e "$tmp/r30/toolchains/.install-0.0.99.lock.d" ] || { echo "FAIL: left .install-0.0.99.lock.d behind" >&2; exit 1; }
mkdir -p "$tmp/r30b/toolchains" "$tmp/r30c/toolchains" "$tmp/r30c-target"
: > "$tmp/r30b/toolchains/.install-0.0.99.lock.d"
rc30b=0
err30b=$(PATH="$tmp/bin30:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r30b" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" 2>&1) || rc30b=$?
[ "$rc30b" -ne 0 ] || { echo "FAIL: succeeded despite non-directory .lock.d" >&2; exit 1; }
printf '%s\n' "$err30b" | grep -q "exists and is not a directory" || { echo "FAIL: wrong non-dir lock.d diagnostic: $err30b" >&2; exit 1; }
ln -s "$tmp/r30c-target" "$tmp/r30c/toolchains/.install-0.0.99.lock.d"
rc30c=0
err30c=$(PATH="$tmp/bin30:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r30c" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" 2>&1) || rc30c=$?
[ "$rc30c" -ne 0 ] || { echo "FAIL: succeeded despite symlinked .lock.d" >&2; exit 1; }
printf '%s\n' "$err30c" | grep -q "exists and is not a directory" || { echo "FAIL: wrong symlink lock.d diagnostic: $err30c" >&2; exit 1; }

# 31. macOS with GNU-style mv on PATH (accepts -Tf, rejects -h) installs and upgrades atomically
mkdir -p "$tmp/bin31" "$tmp/mac-fixture"
acl31=""
if [ "$host" = macos-arm64 ]; then
  mkdir -p "$tmp/r31/bin" "$tmp/r31/toolchains"
  chmod +a 'everyone allow list,add_file,search,add_subdirectory,delete_child,file_inherit,directory_inherit,only_inherit' "$tmp/r31" "$tmp/r31/bin"
  acl31="$tmp/swap31-acl.log"
  for tool31 in chmod stat; do
    if gnu31=$(command -v "g$tool31"); then ln -s "$gnu31" "$tmp/bin31/$tool31"; fi
  done
fi
if [ "$(uname -s)" = "Darwin" ] && [ -x /bin/mv ]; then
  real_mv=/bin/mv
else
  real_mv=$(command -v mv)
fi
real_uname=$(command -v uname)
host_mv_flag=""
for _f31 in -Tf -hf; do
  rm -rf -- "$tmp/probe31"
  mkdir -p -- "$tmp/probe31/d"
  : > "$tmp/probe31/f"
  ln -s -- d "$tmp/probe31/dst"
  ln -s -- f "$tmp/probe31/src"
  if "$real_mv" "$_f31" -- "$tmp/probe31/src" "$tmp/probe31/dst" >/dev/null 2>&1 \
    && [ ! -L "$tmp/probe31/src" ] \
    && [ -L "$tmp/probe31/dst" ] \
    && [ -f "$tmp/probe31/dst" ] \
    && [ ! -L "$tmp/probe31/d/src" ]; then
    host_mv_flag=$_f31
    break
  fi
done
rm -rf -- "$tmp/probe31"
[ -n "$host_mv_flag" ] || { echo "FAIL: host mv ($real_mv) supports neither -Tf nor -hf" >&2; exit 1; }
cat > "$tmp/bin31/uname" <<UNAME31
#!/bin/sh
case "\$*" in
  -sm) printf 'Darwin arm64\n' ;;
  -s) printf 'Darwin\n' ;;
  -m) printf 'arm64\n' ;;
  *) exec "$real_uname" "\$@" ;;
esac
UNAME31
cat > "$tmp/bin31/mv" <<MV31
#!/bin/sh
printf '%s\n' "\$*" >> "\$MV31_LOG"
case "\${1:-}" in
  -Tf|-fT|-hf|-fh)
    if [ -n "\${MV31_ACL_LOG:-}" ]; then
      swap=\${3%/*}
      case "\$swap" in */p) swap=\${swap%/p} ;; esac
      /bin/ls -lde "\$swap" >> "\$MV31_ACL_LOG" || exit 1
    fi
    ;;
esac
case "\${1:-}" in
  -h|-hf|-fh)
    echo "mv: invalid option -- 'h'" >&2
    exit 1
    ;;
  -Tf|-fT)
    shift
    exec "$real_mv" $host_mv_flag "\$@"
    ;;
  *)
    exec "$real_mv" "\$@"
    ;;
esac
MV31
chmod +x "$tmp/bin31/uname" "$tmp/bin31/mv"
arch99_mac="$tmp/mac-fixture/blood-0.0.99-macos-arm64.tar.gz"
arch100_mac="$tmp/mac-fixture/blood-0.0.100-macos-arm64.tar.gz"
cp "$arch99" "$arch99_mac"
cp "$arch100" "$arch100_mac"
printf '%s  blood-0.0.99-macos-arm64.tar.gz\n%s  blood-0.0.100-macos-arm64.tar.gz\n' \
  "$(sha_of "$arch99_mac")" "$(sha_of "$arch100_mac")" > "$tmp/mac-fixture/SHA256SUMS.txt"
: > "$tmp/mv31.log"
MV31_LOG="$tmp/mv31.log" MV31_ACL_LOG="$acl31" PATH="$tmp/bin31:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r31" --archive "$arch99_mac" --checksums "$tmp/mac-fixture/SHA256SUMS.txt" >/dev/null
[ "$(readlink "$tmp/r31/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: GNU mv on Darwin failed initial default symlink" >&2; exit 1; }
[ "$(readlink "$tmp/r31/bin/blood")" = "../default/blood" ] || { echo "FAIL: GNU mv on Darwin failed bin/blood symlink" >&2; exit 1; }
probe31_1=$(grep -c '^-Tf -- .*/p/src ' "$tmp/mv31.log" || true)
[ "$probe31_1" -eq 1 ] || { echo "FAIL: expected exactly 1 -Tf probe on initial install, got $probe31_1: $(cat "$tmp/mv31.log")" >&2; exit 1; }
grep -q "^-Tf -- .*/link ${tmp_re}/r31/bin/blood\$" "$tmp/mv31.log" || { echo "FAIL: -Tf was not used for bin/blood: $(cat "$tmp/mv31.log")" >&2; exit 1; }
grep -q "^-Tf -- .*/link ${tmp_re}/r31/bin/blood-dev\$" "$tmp/mv31.log" || { echo "FAIL: -Tf was not used for bin/blood-dev: $(cat "$tmp/mv31.log")" >&2; exit 1; }
grep -q "^-Tf -- .*/link ${tmp_re}/r31/default\$" "$tmp/mv31.log" || { echo "FAIL: -Tf was not used for default: $(cat "$tmp/mv31.log")" >&2; exit 1; }
! grep -q '^-hf ' "$tmp/mv31.log" || { echo "FAIL: unexpected -hf invocation after -Tf succeeded: $(cat "$tmp/mv31.log")" >&2; exit 1; }
: > "$tmp/mv31.log"
MV31_LOG="$tmp/mv31.log" MV31_ACL_LOG="$acl31" PATH="$tmp/bin31:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.100 --root "$tmp/r31" --archive "$arch100_mac" --checksums "$tmp/mac-fixture/SHA256SUMS.txt" >/dev/null
[ "$(readlink "$tmp/r31/default")" = "toolchains/v0.0.100" ] || { echo "FAIL: GNU mv on Darwin failed upgrade default symlink" >&2; exit 1; }
[ ! -e "$tmp/r31/toolchains/v0.0.99/link" ] && [ ! -L "$tmp/r31/toolchains/v0.0.99/link" ] || { echo "FAIL: GNU mv on Darwin left stray link in v0.0.99" >&2; exit 1; }
leftover31=$(find "$tmp/r31" -name '.tc-link.*')
[ -z "$leftover31" ] || { echo "FAIL: GNU mv on Darwin left .tc-link.* behind: $leftover31" >&2; exit 1; }
probe31_2=$(grep -c '^-Tf -- .*/p/src ' "$tmp/mv31.log" || true)
[ "$probe31_2" -eq 1 ] || { echo "FAIL: expected exactly 1 -Tf probe on upgrade, got $probe31_2: $(cat "$tmp/mv31.log")" >&2; exit 1; }
grep -q "^-Tf -- .*/link ${tmp_re}/r31/bin/blood\$" "$tmp/mv31.log" || { echo "FAIL: -Tf was not used for upgrade bin/blood: $(cat "$tmp/mv31.log")" >&2; exit 1; }
grep -q "^-Tf -- .*/link ${tmp_re}/r31/default\$" "$tmp/mv31.log" || { echo "FAIL: -Tf was not used for upgrade default: $(cat "$tmp/mv31.log")" >&2; exit 1; }
! grep -q '^-hf ' "$tmp/mv31.log" || { echo "FAIL: unexpected -hf invocation on upgrade: $(cat "$tmp/mv31.log")" >&2; exit 1; }
if [ -n "$acl31" ]; then
  [ -s "$acl31" ] || { echo "FAIL: did not inspect symlink temp permissions" >&2; exit 1; }
  if grep -Eq '^[[:space:]]*[0-9]+:' "$acl31"; then
    echo "FAIL: symlink temp directory inherited ACLs" >&2; exit 1
  fi
fi

# 32. mv without -T and with -h acting as --help (exit 0 without moving) falls back cleanly to ln -sfn
mkdir -p "$tmp/bin32"
cat > "$tmp/bin32/mv" <<MV32
#!/bin/sh
case "\${1:-}" in
  -Tf|-fT)
    echo "mv: illegal option -- T" >&2
    exit 1
    ;;
  -hf|-fh|-h)
    echo "usage: mv source target"
    exit 0
    ;;
  *)
    exec "$real_mv" "\$@"
    ;;
esac
MV32
chmod +x "$tmp/bin32/mv"
PATH="$tmp/bin32:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r32" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
[ "$(readlink "$tmp/r32/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: fallback ln -sfn failed initial default symlink" >&2; exit 1; }
PATH="$tmp/bin32:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.100 --root "$tmp/r32" --archive "$arch100" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
[ "$(readlink "$tmp/r32/default")" = "toolchains/v0.0.100" ] || { echo "FAIL: fallback ln -sfn failed upgrade default symlink" >&2; exit 1; }
[ ! -e "$tmp/r32/toolchains/v0.0.99/link" ] && [ ! -L "$tmp/r32/toolchains/v0.0.99/link" ] || { echo "FAIL: fallback ln -sfn left stray link in v0.0.99" >&2; exit 1; }
leftover32=$(find "$tmp/r32" -name '.tc-link.*')
[ -z "$leftover32" ] || { echo "FAIL: fallback ln -sfn left .tc-link.* behind: $leftover32" >&2; exit 1; }

# 33. Nested-staging concurrent publish race (complete+match succeeds; incomplete, mismatch, or symlink dies)
mkdir -p "$tmp/bin33"
cat > "$tmp/bin33/mv" <<MV33
#!/bin/sh
if [ "\${1:-}" = "--" ] && [ \$# -eq 3 ]; then
  case "\$2" in
    */.stage-0.0.99.*)
      case "\$3" in
        */toolchains/v0.0.99)
          case "\${MV33_MODE:-}" in
            complete|interrupt)
              mkdir -p "\$3/std-store" "\$3/payload"
              printf '#!/bin/sh\necho "blood 0.0.99"\n' > "\$3/blood"
              chmod +x "\$3/blood"
              printf 'k2\n' > "\$3/std-store/sysroot.k2"
              printf 'anomalyco/blood\n' > "\$3/.source-repo"
              : > "\$3/.concurrent-winner"
              : > "\$3/payload/keep"
              ;;
            incomplete)
              mkdir -p "\$3"
              ;;
            mismatch)
              mkdir -p "\$3/std-store"
              printf '#!/bin/sh\necho "blood 0.0.99"\n' > "\$3/blood"
              chmod +x "\$3/blood"
              printf 'k2\n' > "\$3/std-store/sysroot.k2"
              printf 'other-org/blood\n' > "\$3/.source-repo"
              ;;
            symlink)
              ln -s "\$MV33_VICTIM" "\$3"
              ;;
          esac
          if [ "\${MV33_MODE:-}" = interrupt ]; then
            "$real_mv" "\$@" || exit \$?
            kill -TERM "\$PPID"
            exit 0
          fi
          ;;
      esac
      ;;
  esac
fi
exec "$real_mv" "\$@"
MV33
chmod +x "$tmp/bin33/mv"

out33a=$(MV33_MODE=complete PATH="$tmp/bin33:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r33a" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt")
printf '%s\n' "$out33a" | grep -q "was installed concurrently at" || { echo "FAIL: 33a missing concurrent install message: $out33a" >&2; exit 1; }
[ -f "$tmp/r33a/toolchains/v0.0.99/.concurrent-winner" ] || { echo "FAIL: 33a wiped concurrent winner" >&2; exit 1; }
[ -f "$tmp/r33a/toolchains/v0.0.99/payload/keep" ] || { echo "FAIL: 33a removed winner's payload directory" >&2; exit 1; }
[ "$(readlink "$tmp/r33a/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: 33a did not update default symlink" >&2; exit 1; }
leftover33a=$(find "$tmp/r33a/toolchains" -name '.stage-*' -o -name '.install-*.lock.d')
[ -z "$leftover33a" ] || { echo "FAIL: 33a left staging/lock behind: $leftover33a" >&2; exit 1; }

rc33b=0
err33b=$(MV33_MODE=incomplete PATH="$tmp/bin33:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r33b" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" 2>&1) || rc33b=$?
[ "$rc33b" -ne 0 ] || { echo "FAIL: 33b succeeded despite incomplete concurrent publish" >&2; exit 1; }
printf '%s\n' "$err33b" | grep -q "concurrent installation raced while publishing" || { echo "FAIL: 33b wrong diagnostic: $err33b" >&2; exit 1; }
leftover33b=$(find "$tmp/r33b/toolchains" -name '.stage-*' -o -name '.install-*.lock.d')
[ -z "$leftover33b" ] || { echo "FAIL: 33b left staging/lock behind: $leftover33b" >&2; exit 1; }

rc33c=0
err33c=$(MV33_MODE=mismatch PATH="$tmp/bin33:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r33c" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" 2>&1) || rc33c=$?
[ "$rc33c" -ne 0 ] || { echo "FAIL: 33c succeeded despite provenance mismatch in concurrent publish" >&2; exit 1; }
printf '%s\n' "$err33c" | grep -q "concurrent installation raced while publishing" || { echo "FAIL: 33c wrong diagnostic: $err33c" >&2; exit 1; }
leftover33c=$(find "$tmp/r33c/toolchains" -name '.stage-*' -o -name '.install-*.lock.d')
[ -z "$leftover33c" ] || { echo "FAIL: 33c left staging/lock behind: $leftover33c" >&2; exit 1; }

mkdir -p "$tmp/r33d-victim"
: > "$tmp/r33d-victim/keep"
rc33d=0
err33d=$(MV33_MODE=symlink MV33_VICTIM="$tmp/r33d-victim" PATH="$tmp/bin33:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r33d" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" 2>&1) || rc33d=$?
[ "$rc33d" -ne 0 ] || { echo "FAIL: 33d succeeded despite symlink race on target_dir" >&2; exit 1; }
printf '%s\n' "$err33d" | grep -q "concurrent installation raced while publishing" || { echo "FAIL: 33d wrong diagnostic: $err33d" >&2; exit 1; }
[ -f "$tmp/r33d-victim/keep" ] || { echo "FAIL: 33d removed existing file in symlink target directory" >&2; exit 1; }
[ -n "$(find "$tmp/r33d-victim" -name '.stage-0.0.99.*')" ] || { echo "FAIL: 33d traversed symlink to remove nested staging dir" >&2; exit 1; }
[ ! -e "$tmp/r33d/default" ] && [ ! -L "$tmp/r33d/default" ] || { echo "FAIL: 33d updated default symlink on symlink race" >&2; exit 1; }
[ ! -e "$tmp/r33d/toolchains/.install-0.0.99.lock.d" ] || { echo "FAIL: 33d left lock behind" >&2; exit 1; }

rc33e=0
MV33_MODE=interrupt PATH="$tmp/bin33:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r33e" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null 2>&1 || rc33e=$?
[ "$rc33e" -eq 143 ] || { echo "FAIL: 33e expected exit 143 on SIGTERM, got $rc33e" >&2; exit 1; }
[ -f "$tmp/r33e/toolchains/v0.0.99/payload/keep" ] || { echo "FAIL: 33e damaged concurrent winner" >&2; exit 1; }
leftover33e=$(find "$tmp/r33e/toolchains" -name '.stage-*' -o -name '.install-*.lock.d')
[ -z "$leftover33e" ] || { echo "FAIL: 33e left staging/lock behind after SIGTERM: $leftover33e" >&2; exit 1; }
[ ! -e "$tmp/r33e/default" ] && [ ! -L "$tmp/r33e/default" ] || { echo "FAIL: 33e updated default after SIGTERM" >&2; exit 1; }

# 34. swap_tmp is cleaned up if mv fails after probing succeeds
mkdir -p "$tmp/bin34"
cat > "$tmp/bin34/mv" <<MV34
#!/bin/sh
printf '%s\n' "\$*" >> "\$MV34_LOG"
case "\$*" in
  *"/p/src "*)
    if [ "\${1:-}" = "$host_mv_flag" ]; then
      exec "$real_mv" "\$@"
    fi
    exit 1
    ;;
  -Tf\ *|-hf\ *)
    echo "mv: simulated swap failure" >&2
    exit 1
    ;;
  *)
    exec "$real_mv" "\$@"
    ;;
esac
MV34
chmod +x "$tmp/bin34/mv"
: > "$tmp/mv34.log"
rc34=0
err34=$(MV34_LOG="$tmp/mv34.log" PATH="$tmp/bin34:$PATH" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --root "$tmp/r34" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" 2>&1) || rc34=$?
[ "$rc34" -ne 0 ] || { echo "FAIL: 34 succeeded despite mv failure" >&2; exit 1; }
printf '%s\n' "$err34" | grep -q "simulated swap failure" || { echo "FAIL: 34 wrong diagnostic: $err34" >&2; exit 1; }
grep -q '/p/src ' "$tmp/mv34.log" || { echo "FAIL: 34 probe did not run" >&2; exit 1; }
grep -q " ${tmp_re}/r34/bin/blood\$" "$tmp/mv34.log" || { echo "FAIL: 34 swap mv did not run" >&2; exit 1; }
leftover34=$(find "$tmp/r34" -name '.tc-link.*')
[ -z "$leftover34" ] || { echo "FAIL: 34 left swap_tmp .tc-link.* behind after mv failure: $leftover34" >&2; exit 1; }

# 35. Replacing the caller's archive after hashing cannot change what is smoke-run or installed
mkdir -p "$tmp/bin35" "$tmp/tmp35" "$tmp/replacement35/std-store"
cat > "$tmp/replacement35/blood" <<'BLOOD35'
#!/bin/sh
: > "${0%/*}/.replacement-smoked"
echo "blood 0.0.99 (replacement)"
BLOOD35
chmod +x "$tmp/replacement35/blood"
printf 'k2\n' > "$tmp/replacement35/std-store/sysroot.k2"
replacement35="$tmp/replacement35.tar.gz"
tar -czf "$replacement35" -C "$tmp/replacement35" blood std-store
real_tar35=$(command -v tar)
if [ "$host" = macos-arm64 ]; then
  chmod +a 'everyone allow list,add_file,search,add_subdirectory,delete_child,file_inherit,directory_inherit,only_inherit' "$tmp/tmp35"
  cat > "$tmp/bin35/tar" <<'TAR35'
#!/bin/sh
set -eu
find "$TMPDIR" -mindepth 1 -exec ls -lde {} + >> "$TEST_TEMP_ACLS"
exec "$TEST_REAL_TAR" "$@"
TAR35
  chmod +x "$tmp/bin35/tar"
fi
source35="$tmp/local archive 35.tar.gz"
cp "$arch99" "$source35"
chmod 0666 "$source35"
if command -v sha256sum >/dev/null 2>&1; then hash35=sha256sum; else hash35=shasum; fi
real_hash35=$(command -v "$hash35")
cat > "$tmp/bin35/$hash35" <<'HASH35'
#!/bin/sh
set -eu
"$TEST_REAL_HASH" "$@"
cp "$TEST_REPLACEMENT" "$TEST_ARCHIVE.swap"
mv -f "$TEST_ARCHIVE.swap" "$TEST_ARCHIVE"
HASH35
chmod +x "$tmp/bin35/$hash35"
(umask 000; PATH="$tmp/bin35:$PATH" TMPDIR="$tmp/tmp35" HOME="$fake_home" \
  TEST_REAL_TAR="$real_tar35" TEST_TEMP_ACLS="$tmp/acl35.log" \
  TEST_REAL_HASH="$real_hash35" TEST_REPLACEMENT="$replacement35" TEST_ARCHIVE="$source35" \
  sh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r35" --archive "$source35" --checksums "$tmp/SHA256SUMS.txt" >/dev/null)
[ "$(sha_of "$source35")" = "$(sha_of "$replacement35")" ] || { echo "FAIL: caller's archive was not replaced" >&2; exit 1; }
r35_dir="$tmp/r35/toolchains/v0.0.99"
[ ! -e "$r35_dir/.replacement-smoked" ] || { echo "FAIL: smoke-ran the replacement archive" >&2; exit 1; }
[ "$("$r35_dir/blood" --version)" = "blood 0.0.99" ] || { echo "FAIL: installed replacement archive after verifying original" >&2; exit 1; }
[ "$(cat "$r35_dir/.archive-sha256")" = "$sha99" ] || { echo "FAIL: receipt did not match the verified archive" >&2; exit 1; }
[ -z "$(ls -A "$tmp/tmp35")" ] || { echo "FAIL: left temporary files after archive swap" >&2; exit 1; }
if [ "$host" = macos-arm64 ]; then
  [ -s "$tmp/acl35.log" ] || { echo "FAIL: did not inspect temporary archive permissions" >&2; exit 1; }
  if grep -Eq '^[[:space:]]*[0-9]+:' "$tmp/acl35.log"; then
    echo "FAIL: temporary archive or derived tar files inherited ACLs" >&2; exit 1
  fi
fi

# 36. Mocked downloads use one private directory before writing sums/archive and
# throughout post-hash archive inspection, even with inherited Darwin ACLs.
mkdir -p "$tmp/bin36" "$tmp/tmp36"
chmod 1777 "$tmp/tmp36"
acl36=""
if [ "$host" = macos-arm64 ]; then
  acl36="$tmp/acl36.log"
  chmod +a 'everyone allow list,add_file,search,add_subdirectory,delete_child,file_inherit,directory_inherit,only_inherit' "$tmp/tmp36"
fi
cat > "$tmp/bin36/$hash35" <<'HASH36'
#!/bin/sh
set -eu
"$TEST_REAL_HASH" "$@"
for archive do :; done
workspace=$(dirname "$archive")
printf '%s\n' "$workspace" > "$TEST_WORKSPACE"
if [ -n "$TEST_DOWNLOAD_ACLS" ]; then
  ls -lde "$workspace" "$archive" "$workspace/SHA256SUMS.txt" >> "$TEST_DOWNLOAD_ACLS"
fi
# The hook runs as the installer; model the external writer only when the
# fixture's known permissive ACL survived, or the directory is not mode 0700.
if [ -z "$(find -P "$workspace" -prune -perm 0700 -print)" ] ||
   { [ -n "$TEST_DOWNLOAD_ACLS" ] && grep -Eq '^[[:space:]]*[0-9]+:' "$TEST_DOWNLOAD_ACLS"; }; then
  cp "$TEST_REPLACEMENT" "$archive.swap"
  mv -f "$archive.swap" "$archive"
  printf '%s\n' replaced > "$TEST_SWAP_RESULT"
else
  printf '%s\n' private > "$TEST_SWAP_RESULT"
fi
HASH36
cat > "$tmp/bin36/tar" <<'TAR36'
#!/bin/sh
set -eu
workspace=$(cat "$TEST_WORKSPACE")
[ "$(find -P "$TMPDIR" -mindepth 1 -maxdepth 1 -print)" = "$workspace" ] || {
  echo "FAIL: download or derived tar files escaped private temp directory" >&2; exit 1
}
if [ -n "$TEST_DOWNLOAD_ACLS" ]; then
  find -P "$TMPDIR" -mindepth 1 -exec ls -lde {} + >> "$TEST_DOWNLOAD_ACLS"
fi
exec "$TEST_REAL_TAR" "$@"
TAR36
chmod +x "$tmp/bin36/$hash35" "$tmp/bin36/tar"
(umask 000; PATH="$tmp/bin36:$tmp/bin25:$PATH" TMPDIR="$tmp/tmp36" HOME="$fake_home" \
  TEST_LOG="$tmp/curl36.log" TEST_SUMS="$tmp/SHA256SUMS.txt" TEST_ARCH="$arch99" \
  TEST_REAL_HASH="$real_hash35" TEST_REAL_TAR="$real_tar35" TEST_REPLACEMENT="$arch100" \
  TEST_DOWNLOAD_ACLS="$acl36" TEST_WORKSPACE="$tmp/workspace36" TEST_SWAP_RESULT="$tmp/swap36" \
  sh "$INSTALLER" --version 0.0.99 --repo example-org/blood --root "$tmp/r36" --no-default >/dev/null)
[ "$(cat "$tmp/swap36")" = private ] || { echo "FAIL: downloaded archive exposed to post-hash replacement" >&2; exit 1; }
[ "$("$tmp/r36/toolchains/v0.0.99/blood" --version)" = "blood 0.0.99" ] || { echo "FAIL: installed replacement download" >&2; exit 1; }
[ "$(cat "$tmp/r36/toolchains/v0.0.99/.archive-sha256")" = "$sha99" ] || { echo "FAIL: downloaded archive receipt mismatch" >&2; exit 1; }
[ -z "$(ls -A "$tmp/tmp36")" ] || { echo "FAIL: left downloaded temp files" >&2; exit 1; }
if [ -n "$acl36" ]; then
  [ -s "$acl36" ] || { echo "FAIL: did not inspect download permissions" >&2; exit 1; }
  if grep -Eq '^[[:space:]]*[0-9]+:' "$acl36"; then
    echo "FAIL: downloaded archive, sums or derived files inherited ACLs" >&2; exit 1
  fi
fi

# 37. Swapping either local input to a device after the pathname checks must
# fail before copying. Limit output even if the original unbounded copy returns.
mkdir -p "$tmp/bin37" "$tmp/tmp37"
real_find37=$(command -v find)
cat > "$tmp/bin37/find" <<'FIND37'
#!/bin/sh
set -eu
case " $* " in
  *' -mindepth 1 -maxdepth 1 -print -quit '*)
    if [ ! -e "$TEST_SWAPPED" ]; then
      ln -sf /dev/zero "$TEST_INPUT"
      : > "$TEST_SWAPPED"
    fi
    ;;
esac
exec "$TEST_REAL_FIND" "$@"
FIND37
chmod +x "$tmp/bin37/find"
for kind in checksums archive; do
  archive37="$tmp/arch37-$kind"
  sums37="$tmp/sums37-$kind"
  cp "$arch99" "$archive37"
  cp "$tmp/SHA256SUMS.txt" "$sums37"
  input37=$archive37
  if [ "$kind" = checksums ]; then input37=$sums37; fi
  rc37=0
  err37=$(ulimit -f 1024; PATH="$tmp/bin37:$PATH" TMPDIR="$tmp/tmp37" HOME="$fake_home" \
    TEST_REAL_FIND="$real_find37" TEST_INPUT="$input37" TEST_SWAPPED="$tmp/swapped37-$kind" \
    sh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r37-$kind" --archive "$archive37" --checksums "$sums37" 2>&1) || rc37=$?
  if [ ! -e "$tmp/swapped37-$kind" ] || [ "$rc37" -eq 0 ] ||
    ! printf '%s\n' "$err37" | grep -qF "$kind must be a regular file"; then
    echo "FAIL: device $kind: $err37" >&2; exit 1
  fi
  [ ! -e "$tmp/r37-$kind" ] && [ -z "$(ls -A "$tmp/tmp37")" ] || { echo "FAIL: device $kind left files" >&2; exit 1; }
done

# 38. The opened length bounds the copy, and a size change after the read is
# still rejected. Exercise both inputs, including all cleanup paths.
mkdir -p "$tmp/bin38" "$tmp/tmp38"
real_head38=$(command -v head)
cat > "$tmp/bin38/head" <<'HEAD38'
#!/bin/sh
set -eu
copy=0
if [ -f "$TEST_COUNT" ]; then IFS= read -r copy < "$TEST_COUNT"; fi
copy=$((copy + 1))
printf '%s\n' "$copy" > "$TEST_COUNT"
if [ "$copy" -ne "$TEST_COPY" ]; then exec "$TEST_REAL_HEAD" "$@"; fi
if [ "$TEST_CHANGE" = grow ]; then
  dd if=/dev/zero bs=65536 count=4 >> "$TEST_INPUT" 2>/dev/null
fi
"$TEST_REAL_HEAD" "$@"
if [ "$TEST_CHANGE" = shrink ]; then : > "$TEST_INPUT"; fi
set -- "$TMPDIR"/blood-install.*/"$TEST_SNAPSHOT"
wc -c < "$1" > "$TEST_COPIED"
HEAD38
chmod +x "$tmp/bin38/head"
for kind in checksums archive; do
  for change in grow shrink; do
    case38="$kind-$change"
    archive38="$tmp/arch38-$case38"
    sums38="$tmp/sums38-$case38"
    cp "$arch99" "$archive38"
    cp "$tmp/SHA256SUMS.txt" "$sums38"
    if [ "$kind" = checksums ]; then
      input38=$sums38; copy38=1; snapshot38=SHA256SUMS.txt
    else
      input38=$archive38; copy38=2; snapshot38="blood-0.0.99-$host.tar.gz"
    fi
    size38=$(wc -c < "$input38")
    rc38=0
    err38=$(PATH="$tmp/bin38:$PATH" TMPDIR="$tmp/tmp38" HOME="$fake_home" \
      TEST_REAL_HEAD="$real_head38" TEST_COUNT="$tmp/count38-$case38" TEST_COPY="$copy38" \
      TEST_CHANGE="$change" TEST_INPUT="$input38" TEST_SNAPSHOT="$snapshot38" TEST_COPIED="$tmp/copied38-$case38" \
      sh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r38-$case38" --archive "$archive38" --checksums "$sums38" 2>&1) || rc38=$?
    if [ "$rc38" -eq 0 ] || ! printf '%s\n' "$err38" | grep -qF "$kind changed size while copying"; then
      echo "FAIL: $case38: $err38" >&2; exit 1
    fi
    copied38=$(cat "$tmp/copied38-$case38")
    expected38=$((size38 + 1))
    if [ "$change" = shrink ]; then expected38=$((size38 + 0)); fi
    [ "$copied38" -eq "$expected38" ] || { echo "FAIL: $case38 copied $copied38, expected $expected38" >&2; exit 1; }
    [ ! -e "$tmp/r38-$case38" ] && [ -z "$(ls -A "$tmp/tmp38")" ] || { echo "FAIL: $case38 left files" >&2; exit 1; }
  done
done

# 39. Reject oversized sparse regular inputs before copying them.
mkdir -p "$tmp/tmp39"
for kind in checksums archive; do
  archive39="$tmp/arch39-$kind"
  sums39="$tmp/sums39-$kind"
  cp "$arch99" "$archive39"
  cp "$tmp/SHA256SUMS.txt" "$sums39"
  if [ "$kind" = checksums ]; then input39=$sums39; limit39=1048576
  else input39=$archive39; limit39=536870912; fi
  dd if=/dev/zero of="$input39" bs=1 count=1 seek="$limit39" 2>/dev/null
  rc39=0
  err39=$(ulimit -f 1024; TMPDIR="$tmp/tmp39" HOME="$fake_home" \
    sh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r39-$kind" --archive "$archive39" --checksums "$sums39" 2>&1) || rc39=$?
  if [ "$rc39" -eq 0 ] || ! printf '%s\n' "$err39" | grep -qF "$kind exceeds maximum size of $limit39 bytes"; then
    echo "FAIL: oversized $kind: $err39" >&2; exit 1
  fi
  [ ! -e "$tmp/r39-$kind" ] && [ -z "$(ls -A "$tmp/tmp39")" ] || { echo "FAIL: oversized $kind left files" >&2; exit 1; }
done

# 40. Keep the staged executable behind a private directory even when tar restores
# a permissive "." entry or the staging parent has an inheritable Darwin ACL.
mkdir -p "$tmp/bin40" "$tmp/p40/std-store" "$tmp/r40/toolchains"
cat > "$tmp/p40/blood" <<'BLOOD40'
#!/bin/sh
: > "${0%/*}/.smoke-ran"
echo "blood 0.0.90"
BLOOD40
chmod +x "$tmp/p40/blood"
chmod 0777 "$tmp/p40"
printf 'k2\n' > "$tmp/p40/std-store/sysroot.k2"
arch40="$tmp/blood-0.0.90-$host.tar.gz"
tar -czf "$arch40" -C "$tmp/p40" .
printf '%s  blood-0.0.90-%s.tar.gz\n' "$(sha_of "$arch40")" "$host" > "$tmp/SUMS40.txt"
if [ "$host" = macos-arm64 ]; then
  chmod +a 'everyone allow list,add_file,search,add_subdirectory,delete_child,file_inherit,directory_inherit,only_inherit' "$tmp/r40/toolchains"
fi
cat > "$tmp/bin40/tar" <<'TAR40'
#!/bin/sh
set -eu
"$TEST_REAL_TAR" "$@"
case "$1" in
  -x*)
    stage=$(find -P "$TEST_TOOLCHAINS" -mindepth 1 -maxdepth 1 -type d -name '.stage-*')
    [ -n "$stage" ] && [ -n "$(find -P "$stage" -prune -perm 0700 -print)" ] || {
      echo "FAIL: tar left the executable exposed through the stage directory" >&2; exit 1
    }
    if [ "$TEST_HOST" = macos-arm64 ]; then
      ls -lde "$stage" > "$TEST_STAGE_ACLS"
      if grep -Eq '^[[:space:]]*[0-9]+:' "$TEST_STAGE_ACLS"; then
        echo "FAIL: stage directory inherited ACLs" >&2; exit 1
      fi
    fi
    ;;
esac
TAR40
chmod +x "$tmp/bin40/tar"
(umask 000; PATH="$tmp/bin40:$PATH" TEST_REAL_TAR="$real_tar35" TEST_TOOLCHAINS="$tmp/r40/toolchains" \
  TEST_HOST="$host" TEST_STAGE_ACLS="$tmp/acl40.log" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.90 --no-default --root "$tmp/r40" --archive "$arch40" --checksums "$tmp/SUMS40.txt" >/dev/null)
[ -f "$tmp/r40/toolchains/v0.0.90/.smoke-ran" ] || { echo "FAIL: did not smoke-run the staged executable" >&2; exit 1; }
[ -z "$(find -P "$tmp/r40/toolchains" -name '.stage-*')" ] || { echo "FAIL: left private staging directory" >&2; exit 1; }

# 41. Smoke check and system commands execute absolute binaries, bypassing builtins and caller PATH
mkdir -p "$tmp/bin41" "$tmp/tmp41" "$tmp/empty41" "$tmp/sys41" "$tmp/cwd41/rel41"
printf '#!/bin/sh\necho HIJACKED_ENV >&2\nexit 99\n' > "$tmp/bin41/env"
chmod +x "$tmp/bin41/env"
cp "$tmp/bin41/env" "$tmp/cwd41/env"
cp "$tmp/bin41/env" "$tmp/cwd41/rel41/env"
if [ "$host" = macos-arm64 ]; then
  cat > "$tmp/bin41/chmod" <<'CHMOD41'
#!/bin/sh
case "${1:-}" in
  -N|0700) echo HIJACKED_CHMOD >&2; exit 98 ;;
esac
exec /bin/chmod "$@"
CHMOD41
  cat > "$tmp/bin41/stat" <<'STAT41'
#!/bin/sh
if [ "${1:-}" = "-f" ]; then echo HIJACKED_STAT >&2; exit 97; fi
exec /usr/bin/stat "$@"
STAT41
  chmod +x "$tmp/bin41/chmod" "$tmp/bin41/stat"
fi
PATH="$tmp/bin41:$PATH" TMPDIR="$tmp/tmp41" HOME="$fake_home" \
  sh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r41-path" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
[ -x "$tmp/r41-path/toolchains/v0.0.99/blood" ] || { echo "FAIL: hijacked PATH env broke install" >&2; exit 1; }
for artifact41 in .smoke.err .smoke.mark; do
  [ ! -e "$tmp/r41-path/toolchains/v0.0.99/$artifact41" ] && [ ! -L "$tmp/r41-path/toolchains/v0.0.99/$artifact41" ] || {
    echo "FAIL: left $artifact41 in published toolchain" >&2; exit 1
  }
done

block41=":"
for tool41 in env uname chmod stat; do
  if [ -f "/usr/bin/$tool41" ] && [ -x "/usr/bin/$tool41" ]; then
    ln -s "/usr/bin/$tool41" "$tmp/sys41/$tool41"
    block41="$block41$tool41:"
  elif [ -f "/bin/$tool41" ] && [ -x "/bin/$tool41" ]; then
    ln -s "/bin/$tool41" "$tmp/sys41/$tool41"
    block41="$block41$tool41:"
  fi
done

# Simulate a failing shell builtin on `command -p` for every tool present in /usr/bin or /bin.
if command -v bash >/dev/null 2>&1; then
  for bash_mode41 in default posix; do
    if [ "$bash_mode41" = posix ]; then
      set -- --posix -c
    else
      set -- -c
    fi
    BASH_ENV= PATH="$tmp/bin41:$PATH" TMPDIR="$tmp/tmp41" HOME="$fake_home" TEST_BLOCK41="$block41" \
      bash "$@" '
        env() { return 1; }
        command() {
          if [ "${1:-}" = "-p" ]; then
            case "$TEST_BLOCK41" in
              *":${2:-}:"*) return 1 ;;
            esac
          fi
          builtin command "$@"
        }
        inst=$1; shift
        . "$inst"
      ' bash "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r41-builtin-$bash_mode41" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
    [ -x "$tmp/r41-builtin-$bash_mode41/toolchains/v0.0.99/blood" ] || {
      echo "FAIL: simulated command -p builtin ($bash_mode41) broke install" >&2; exit 1
    }
  done
else
  echo "note: skipping bash command -p builtin simulation in test 41 (bash not found)" >&2
fi

# Exercise `getconf PATH` resolution in pure POSIX sh: skip relative, empty (`::`), and `//` entries.
sed \
  -e 's|for _sys_dir in /usr/bin /bin;|for _sys_dir in "$TEST_EMPTY_SYS";|' \
  -e 's|/usr/bin/getconf|"$TEST_GETCONF"|g' \
  -e 's|/bin/getconf|"$TEST_GETCONF"|g' \
  "$INSTALLER" > "$tmp/install-41.sh"
[ "$(grep -c -e 'TEST_EMPTY_SYS' "$tmp/install-41.sh")" -eq 1 ] || { echo "FAIL: install-41.sh TEST_EMPTY_SYS drift" >&2; exit 1; }
[ "$(grep -c -e 'TEST_GETCONF' "$tmp/install-41.sh")" -eq 4 ] || { echo "FAIL: install-41.sh TEST_GETCONF drift" >&2; exit 1; }
cat > "$tmp/getconf41" <<'GC41'
#!/bin/sh
[ "${1:-}" = "PATH" ] || exit 1
: > "$TEST_GC_MARK"
printf '%s\n' "$TEST_SYS_PATH"
GC41
cat > "$tmp/getconf41-fail" <<'GCF41'
#!/bin/sh
: > "$TEST_GC_MARK"
printf '%s\n' "$TEST_BAD_PATH"
exit 1
GCF41
chmod +x "$tmp/getconf41" "$tmp/getconf41-fail"

case "$tmp" in
  *:*) echo "note: skipping getconf PATH test (tmp path contains ':')" >&2 ;;
  *)
    if [ -x "$tmp/sys41/env" ] && [ -x "$tmp/sys41/uname" ]; then
      (cd "$tmp/cwd41" && PATH="$tmp/bin41:$PATH" TMPDIR="$tmp/tmp41" HOME="$fake_home" \
        TEST_EMPTY_SYS="$tmp/empty41" TEST_GETCONF="$tmp/getconf41" TEST_GC_MARK="$tmp/gc41.called" \
        TEST_SYS_PATH="rel41::/$tmp/bin41:$tmp/sys41//:" \
        sh "$tmp/install-41.sh" --version 0.0.99 --no-default --root "$tmp/r41-getconf" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null)
      [ -f "$tmp/gc41.called" ] || { echo "FAIL: getconf41 was not invoked" >&2; exit 1; }
      [ -x "$tmp/r41-getconf/toolchains/v0.0.99/blood" ] || { echo "FAIL: getconf PATH lookup did not find system tools" >&2; exit 1; }

      # A failing getconf that prints a path to stdout must have its output discarded.
      PATH="$tmp/bin41:$PATH" TMPDIR="$tmp/tmp41" HOME="$fake_home" \
        TEST_EMPTY_SYS="$tmp/empty41" TEST_GETCONF="$tmp/getconf41-fail" TEST_GC_MARK="$tmp/gc41-fail.called" \
        TEST_BAD_PATH="$tmp/bin41" \
        sh "$tmp/install-41.sh" --version 0.0.99 --no-default --root "$tmp/r41-gcfail" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null
      [ -f "$tmp/gc41-fail.called" ] || { echo "FAIL: getconf41-fail was not invoked" >&2; exit 1; }
      [ -x "$tmp/r41-gcfail/toolchains/v0.0.99/blood" ] || { echo "FAIL: failing getconf stdout was not discarded" >&2; exit 1; }
    else
      echo "note: skipping getconf PATH test (env or uname absent from /usr/bin and /bin)" >&2
    fi
    ;;
esac

if [ "$host" = macos-arm64 ] && [ -x /bin/ksh ]; then
  mkdir -p "$tmp/bin41-ksh"
  write_fake_curl "$tmp/bin41-ksh/curl" <<'CURL41'
case "$out" in
  */SHA256SUMS.txt) cp "$TEST_KSH_SUMS" "$out" ;;
  *) cp "$TEST_KSH_ARCH" "$out" ;;
esac
CURL41
  PATH="$tmp/bin41-ksh:$tmp/bin41:$PATH" TMPDIR="$tmp/tmp41" HOME="$fake_home" \
    TEST_KSH_SUMS="$tmp/SHA256SUMS.txt" TEST_KSH_ARCH="$arch99" \
    /bin/ksh -c '
      set -eu
      builtin getconf chmod uname
      case "$(whence -v chmod)" in
        *builtin*) ;;
        *) echo "FAIL: ksh chmod is not a builtin" >&2; exit 1 ;;
      esac
      inst=$1; shift
      . "$inst"
    ' ksh "$INSTALLER" --version 0.0.99 --no-default --root "$tmp/r41-ksh" >/dev/null
  [ -x "$tmp/r41-ksh/toolchains/v0.0.99/blood" ] || { echo "FAIL: ksh builtin chmod/uname broke install" >&2; exit 1; }
fi
left41=$(ls -A "$tmp/tmp41") || { echo "FAIL: could not list tmp41" >&2; exit 1; }
[ -z "$left41" ] || { echo "FAIL: test 41 left temp files: $left41" >&2; exit 1; }

# 42. Smoke check distinguishes pre-exec launch failures and preserves stdout and stderr
mkdir -p "$tmp/tmp42" "$tmp/empty42" "$tmp/env42"
HOME="$fake_home" TMPDIR="$tmp/tmp42" sh "$INSTALLER" --version 0.0.99 --root "$tmp/r42" --archive "$arch99" --checksums "$tmp/SHA256SUMS.txt" >/dev/null

# Pre-exec launch failures in pure POSIX sh via instrumented resolver pointing env at a stub.
cat > "$tmp/env42/env" <<'ENV42'
#!/bin/sh
: > "$TEST_ENV_MARK"
[ -z "${TEST_ENV_ERR:-}" ] || printf '%s\n' "$TEST_ENV_ERR" >&2
[ -z "${TEST_ENV_OUT:-}" ] || printf '%s\n' "$TEST_ENV_OUT"
exit "$TEST_ENV_RC"
ENV42
cat > "$tmp/getconf42" <<'GC42'
#!/bin/sh
[ "${1:-}" = "PATH" ] || exit 1
printf '%s\n' "$TEST_SYS42"
GC42
chmod +x "$tmp/env42/env" "$tmp/getconf42"
sed \
  -e 's|for _sys_dir in /usr/bin /bin;|for _sys_dir in "$TEST_EMPTY_SYS";|' \
  -e 's|/usr/bin/getconf|"$TEST_GETCONF"|g' \
  -e 's|/bin/getconf|"$TEST_GETCONF"|g' \
  "$INSTALLER" > "$tmp/install-42.sh"
[ "$(grep -c -e 'TEST_EMPTY_SYS' "$tmp/install-42.sh")" -eq 1 ] || { echo "FAIL: install-42.sh drift" >&2; exit 1; }

case "$tmp" in
  *:*) echo "note: skipping pre-exec test 42 (tmp path contains ':')" >&2 ;;
  *)
    for case42 in silent-exit1:1:: both-exit73:73:ENV_ERR:ENV_OUT noop-exit0:0::ENV_NOOP; do
      IFS=: read -r name42 code42 serr42 sout42 <<CASE42
$case42
CASE42
      rm -f "$tmp/env42.called"
      rc42=0
      err42=$(TMPDIR="$tmp/tmp42" HOME="$fake_home" TEST_EMPTY_SYS="$tmp/empty42" \
        TEST_GETCONF="$tmp/getconf42" TEST_SYS42="$tmp/env42:$tmp/sys41" \
        TEST_ENV_MARK="$tmp/env42.called" TEST_ENV_RC="$code42" TEST_ENV_ERR="$serr42" TEST_ENV_OUT="$sout42" \
        sh "$tmp/install-42.sh" --version 0.0.100 --root "$tmp/r42" --archive "$arch100" --checksums "$tmp/SHA256SUMS.txt" 2>&1 >/dev/null) || rc42=$?
      [ -f "$tmp/env42.called" ] || { echo "FAIL: pre-exec $name42 did not invoke env stub" >&2; exit 1; }
      [ "$rc42" -ne 0 ] || { echo "FAIL: pre-exec $name42 succeeded" >&2; exit 1; }
      printf '%s\n' "$err42" | grep -qF -e "failed to launch smoke check for staged blood binary (exit $code42;" || { echo "FAIL: pre-exec $name42 wrong message: $err42" >&2; exit 1; }
      if printf '%s\n' "$err42" | grep -qF -e "incompatible CPU/libc"; then
        echo "FAIL: pre-exec $name42 blamed CPU/libc: $err42" >&2; exit 1
      fi
      if [ -n "$serr42" ] && [ -n "$sout42" ]; then
        printf '%s\n' "$err42" | grep -qF -e "stderr: $serr42" || { echo "FAIL: pre-exec $name42 dropped stderr label: $err42" >&2; exit 1; }
        printf '%s\n' "$err42" | grep -qF -e "stdout: $sout42" || { echo "FAIL: pre-exec $name42 dropped stdout label: $err42" >&2; exit 1; }
      elif [ -n "$sout42" ]; then
        printf '%s\n' "$err42" | grep -qF -e "$sout42" || { echo "FAIL: pre-exec $name42 dropped stdout: $err42" >&2; exit 1; }
        if printf '%s\n' "$err42" | grep -qF -e "stderr:"; then
          echo "FAIL: pre-exec $name42 added empty stderr label: $err42" >&2; exit 1
        fi
      else
        printf '%s\n' "$err42" | grep -qF -e "<empty>" || { echo "FAIL: pre-exec $name42 missing <empty>: $err42" >&2; exit 1; }
      fi
    done
    [ ! -e "$tmp/r42/toolchains/v0.0.100" ] && [ ! -L "$tmp/r42/toolchains/v0.0.100" ] || { echo "FAIL: pre-exec failure published toolchain" >&2; exit 1; }
    [ "$(readlink "$tmp/r42/default")" = "toolchains/v0.0.99" ] || { echo "FAIL: pre-exec failure moved default symlink" >&2; exit 1; }
    stage42=$(find -P "$tmp/r42/toolchains" -name '.stage-*') || { echo "FAIL: could not scan staging dirs" >&2; exit 1; }
    [ -z "$stage42" ] || { echo "FAIL: pre-exec failure left staging dir: $stage42" >&2; exit 1; }
    ;;
esac

# Post-checkpoint failures (capture stderr only to prove stdout is routed through die).
make_smoke_case42() {
  _mc_name=$1 _mc_ver=$2
  mkdir -p "$tmp/p42-$_mc_name/std-store"
  printf 'k2\n' > "$tmp/p42-$_mc_name/std-store/sysroot.k2"
  chmod +x "$tmp/p42-$_mc_name/blood"
  _mc_arch="$tmp/blood-$_mc_ver-$host.tar.gz"
  tar -czf "$_mc_arch" -C "$tmp/p42-$_mc_name" blood std-store
  printf '%s  blood-%s-%s.tar.gz\n' "$(sha_of "$_mc_arch")" "$_mc_ver" "$host" > "$tmp/SUMS42-$_mc_name.txt"
}

mkdir -p "$tmp/p42-both" "$tmp/p42-stdout" "$tmp/p42-empty" "$tmp/p42-ws" "$tmp/p42-special" "$tmp/p42-badinterp" "$tmp/p42-okerr"
cat > "$tmp/p42-both/blood" <<'B42'
#!/bin/sh
printf '%s\n' 'LOADER_WARN' >&2
printf '%s\n' 'STDOUT_DETAIL'
exit 42
B42
cat > "$tmp/p42-stdout/blood" <<'B42'
#!/bin/sh
printf '%s\n' 'ONLY_STDOUT'
exit 1
B42
cat > "$tmp/p42-empty/blood" <<'B42'
#!/bin/sh
exit 1
B42
cat > "$tmp/p42-ws/blood" <<'B42'
#!/bin/sh
printf '   \t  \n' >&2
printf '   \n'
exit 1
B42
cat > "$tmp/p42-special/blood" <<'B42'
#!/bin/sh
printf '%s\n' '-flag %s \literal' >&2
exit 7
B42
printf '#!/nonexistent/blood-missing-interp\n' > "$tmp/p42-badinterp/blood"
cat > "$tmp/p42-okerr/blood" <<'B42'
#!/bin/sh
printf '%s\n' 'DIAG_STDERR' >&2
printf '%s\n' 'wrong 1.2.3'
exit 0
B42

make_smoke_case42 both 0.0.89
make_smoke_case42 stdout 0.0.88
make_smoke_case42 empty 0.0.87
make_smoke_case42 ws 0.0.86
make_smoke_case42 special 0.0.85
make_smoke_case42 badinterp 0.0.84
make_smoke_case42 okerr 0.0.83

run_smoke_fail42() {
  _rf_name=$1 _rf_ver=$2
  _rf_rc=0
  err42b=$(TMPDIR="$tmp/tmp42" HOME="$fake_home" \
    sh "$INSTALLER" --version "$_rf_ver" --no-default --root "$tmp/r42" \
    --archive "$tmp/blood-$_rf_ver-$host.tar.gz" --checksums "$tmp/SUMS42-$_rf_name.txt" 2>&1 >/dev/null) || _rf_rc=$?
  [ "$_rf_rc" -ne 0 ] || { echo "FAIL: post-exec $_rf_name succeeded" >&2; exit 1; }
  [ ! -e "$tmp/r42/toolchains/v$_rf_ver" ] && [ ! -L "$tmp/r42/toolchains/v$_rf_ver" ] || {
    echo "FAIL: post-exec $_rf_name published toolchain" >&2; exit 1
  }
}

run_smoke_fail42 both 0.0.89
printf '%s\n' "$err42b" | grep -qF -e "staged blood binary failed to run --version (exit 42; incompatible CPU/libc or corrupt archive):" || { echo "FAIL: both prefix: $err42b" >&2; exit 1; }
printf '%s\n' "$err42b" | grep -qF -e "stderr: LOADER_WARN" || { echo "FAIL: both stderr: $err42b" >&2; exit 1; }
printf '%s\n' "$err42b" | grep -qF -e "stdout: STDOUT_DETAIL" || { echo "FAIL: both stdout: $err42b" >&2; exit 1; }

run_smoke_fail42 stdout 0.0.88
printf '%s\n' "$err42b" | grep -qF -e "staged blood binary failed to run --version (exit 1; incompatible CPU/libc or corrupt archive): ONLY_STDOUT" || { echo "FAIL: stdout-only: $err42b" >&2; exit 1; }

run_smoke_fail42 empty 0.0.87
printf '%s\n' "$err42b" | grep -qF -e "staged blood binary failed to run --version (exit 1; incompatible CPU/libc or corrupt archive): <empty>" || { echo "FAIL: empty: $err42b" >&2; exit 1; }

run_smoke_fail42 ws 0.0.86
printf '%s\n' "$err42b" | grep -qF -e "staged blood binary failed to run --version (exit 1; incompatible CPU/libc or corrupt archive): <empty>" || { echo "FAIL: ws-only: $err42b" >&2; exit 1; }

run_smoke_fail42 special 0.0.85
printf '%s\n' "$err42b" | grep -qF -e '(exit 7; incompatible CPU/libc or corrupt archive): -flag %s \literal' || { echo "FAIL: special chars: $err42b" >&2; exit 1; }

run_smoke_fail42 badinterp 0.0.84
printf '%s\n' "$err42b" | grep -qE 'staged blood binary failed to run --version \(exit (1|126|127); incompatible CPU/libc or corrupt archive\):' || { echo "FAIL: badinterp: $err42b" >&2; exit 1; }

run_smoke_fail42 okerr 0.0.83
printf '%s\n' "$err42b" | grep -qF -e "staged blood --version produced unexpected output: wrong 1.2.3 (stderr: DIAG_STDERR)" || { echo "FAIL: okerr: $err42b" >&2; exit 1; }

stage42b=$(find -P "$tmp/r42/toolchains" -name '.stage-*') || { echo "FAIL: could not scan staging dirs" >&2; exit 1; }
[ -z "$stage42b" ] || { echo "FAIL: post-exec failure left staging dir: $stage42b" >&2; exit 1; }
left42=$(ls -A "$tmp/tmp42") || { echo "FAIL: could not list tmp42" >&2; exit 1; }
[ -z "$left42" ] || { echo "FAIL: test 42 left temp files: $left42" >&2; exit 1; }

# 43. Prints Upgrade guide, API diff, and Agent skill only for non-symlink regular files
! printf '%s\n' "$out" | grep -qE '^(Upgrade guide|API diff|Agent skill):' || { echo "FAIL: printed absent release docs: $out" >&2; exit 1; }
mkdir -p "$tmp/p43/std-store" "$tmp/p43/share/migrations" "$tmp/p43/share/skill" "$tmp/h43" "$tmp/out43"
printf '#!/bin/sh\necho "blood 0.0.101"\n' > "$tmp/p43/blood"
chmod +x "$tmp/p43/blood"
printf 'k2\n' > "$tmp/p43/std-store/sysroot.k2"
printf 'u\n' > "$tmp/p43/share/migrations/UPGRADE.md"
printf 'd\n' > "$tmp/p43/share/migrations/api-diff.txt"
printf 's\n' > "$tmp/p43/share/skill/SKILL.md"
arch43="$tmp/blood-0.0.101-$host.tar.gz"
tar -czf "$arch43" -C "$tmp/p43" blood std-store share
printf '%s  blood-0.0.101-%s.tar.gz\n' "$(sha_of "$arch43")" "$host" > "$tmp/SUMS43.txt"
out43=$(HOME="$tmp/h43" sh "$INSTALLER" --version 0.0.101 --archive "$arch43" --checksums "$tmp/SUMS43.txt")
td43="$tmp/h43/.blood/toolchains/v0.0.101"
printf '%s\n' "$out43" | grep -qF "Upgrade guide: $td43/share/migrations/UPGRADE.md" || { echo "FAIL: missing Upgrade guide: $out43" >&2; exit 1; }
printf '%s\n' "$out43" | grep -qF "API diff: $td43/share/migrations/api-diff.txt" || { echo "FAIL: missing API diff: $out43" >&2; exit 1; }
printf '%s\n' "$out43" | grep -qF "Agent skill: $td43/share/skill/SKILL.md" || { echo "FAIL: missing Agent skill: $out43" >&2; exit 1; }
printf 'x\n' > "$tmp/out43/api-diff.txt"
printf 'x\n' > "$tmp/out43/SKILL.md"
rm -f "$td43/share/migrations/api-diff.txt"
ln -s "$tmp/out43/api-diff.txt" "$td43/share/migrations/api-diff.txt"
rm -rf "$td43/share/skill"
ln -s "$tmp/out43" "$td43/share/skill"
out43b=$(HOME="$tmp/h43" sh "$INSTALLER" --version 0.0.101 --archive "$arch43" --checksums "$tmp/SUMS43.txt")
printf '%s\n' "$out43b" | grep -qF "Upgrade guide: $td43/share/migrations/UPGRADE.md" || { echo "FAIL: missing Upgrade guide on rerun: $out43b" >&2; exit 1; }
! printf '%s\n' "$out43b" | grep -qF "API diff:" || { echo "FAIL: printed symlinked API diff: $out43b" >&2; exit 1; }
! printf '%s\n' "$out43b" | grep -qF "Agent skill:" || { echo "FAIL: printed symlinked skill dir: $out43b" >&2; exit 1; }

echo "ok: install_sh_test (43/43)"
