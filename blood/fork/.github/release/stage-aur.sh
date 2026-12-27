#!/usr/bin/env bash
# stage-aur.sh <tool> <version> <out-dir>: renders <tool>-bin's PKGBUILD and .SRCINFO from the
# published stable manifest, then builds, installs and runs it. No secrets.
#
# x86_64 takes linux-x64-baseline (linux-x64 needs AVX2 and would SIGILL on older CPUs) and
# aarch64 takes linux-arm64, when the release has them. tools.json's "aur_provides": false keeps a
# package from claiming its tool's name when another AUR package owns it; "depends" become
# optdepends on the tools' own -bin packages.
. "$(dirname "$0")/lib.sh"

tool=$1 version=$2 out=$3
summary=$(tool_field "$tool" summary)
homepage=$(tool_field "$tool" homepage)
m=$(manifest "$tool" stable "$version")
has() { jq -e --arg t "$1" '.release.targets[$t]' <<< "$m" > /dev/null; }
target() { jq -er --arg t "$1" --arg f "$2" '.release.targets[$t][$f]' <<< "$m"; }

x86=linux-x64
has linux-x64-baseline && x86=linux-x64-baseline
arches="'x86_64'"
sources="source_x86_64=(\"$tool-$version-$x86.tar.gz::https://anoma.ly$(target "$x86" url)\")
sha256sums_x86_64=('$(target "$x86" sha256)')"
if has linux-arm64; then
  arches="$arches 'aarch64'"
  sources="$sources
source_aarch64=(\"$tool-$version-linux-arm64.tar.gz::https://anoma.ly$(target linux-arm64 url)\")
sha256sums_aarch64=('$(target linux-arm64 sha256)')"
fi
claims=
if [ "$(jq -r --arg t "$tool" '.[$t] | if has("aur_provides") then .aur_provides else true end' "$(dirname "$0")/tools.json")" = true ]; then
  claims="provides=('$tool')
conflicts=('$tool')
"
fi
optdepends=
deps=$(jq -r --arg t "$tool" '(.[$t].depends // []) | map("\u0027\(.)-bin\u0027") | join(" ")' "$(dirname "$0")/tools.json")
[ -z "$deps" ] || optdepends="optdepends=($deps)
"
mkdir -p "$out"
cat > "$out/PKGBUILD" <<EOF
# Maintainer: Anomaly <releases@anoma.ly>
pkgname=$tool-bin
pkgver=$version
pkgrel=1
pkgdesc="$summary"
arch=($arches)
url="$homepage"
license=('MIT')
$claims${optdepends}depends=('glibc')
options=('!debug' '!strip')
$sources

package() {
  install -Dm755 "\$srcdir/$tool" "\$pkgdir/usr/bin/$tool"
  install -Dm644 "\$srcdir/LICENSE" "\$pkgdir/usr/share/licenses/\$pkgname/LICENSE"
  if [ -f "\$srcdir/UNICODE-LICENSE.txt" ]; then
    install -Dm644 "\$srcdir/UNICODE-LICENSE.txt" "\$pkgdir/usr/share/licenses/\$pkgname/UNICODE-LICENSE.txt"
  fi
  if [ -f "\$srcdir/THIRD-PARTY-NOTICES.md" ]; then
    install -Dm644 "\$srcdir/THIRD-PARTY-NOTICES.md" "\$pkgdir/usr/share/licenses/\$pkgname/THIRD-PARTY-NOTICES.md"
  fi
}
EOF
(cd "$out" && makepkg --printsrcinfo > .SRCINFO && namcap PKGBUILD && makepkg -f --noconfirm)
