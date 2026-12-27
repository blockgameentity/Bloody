#!/usr/bin/env bash
# stage-homebrew.sh <tool> <version> <out-dir>: renders <tool>.rb for anomalyco/homebrew-tap from
# the published stable manifest. The workflow checks it with brew. No secrets.
#
# macOS takes macos-arm64; Linux takes linux-arm64 on arm, and on Intel linux-x64 when the CPU has
# AVX2, else linux-x64-baseline. tools.json's "depends" become depends_on the other tools' formulas.
#
# brew tap and brew readall load every formula on every OS and CPU, and a formula with no URL on
# any of them breaks the whole tap. So every OS and CPU gets a URL: a platform without a build gets
# another build's URL and a depends_on arch: that refuses it at install time.
. "$(dirname "$0")/lib.sh"

tool=$1 version=$2 out=$3
summary=$(tool_field "$tool" summary)
homepage=$(tool_field "$tool" homepage)
m=$(manifest "$tool" stable "$version")
has() { jq -e --arg t "$1" '.release.targets[$t]' <<< "$m" > /dev/null; }
target() { jq -er --arg t "$1" --arg f "$2" '.release.targets[$t][$f]' <<< "$m"; }
# file <target> <indent>: the url and sha256 lines for one target.
file() {
  printf '%surl "https://anoma.ly%s"\n%ssha256 "%s"\n' "$2" "$(target "$1" url)" "$2" "$(target "$1" sha256)"
}
class=$(printf '%s' "$tool" | awk -F- '{ for (i = 1; i <= NF; i++) printf "%s", toupper(substr($i, 1, 1)) substr($i, 2) }')
has macos-arm64 || die "$tool $version has no macos-arm64 target."
has linux-x64 || die "$tool $version has no linux-x64 target."

linux_intel=$(file linux-x64 "      ")
if has linux-x64-baseline; then
  linux_intel="      if Hardware::CPU.avx2?
$(file linux-x64 "        ")
      else
$(file linux-x64-baseline "        ")
      end"
fi
if has linux-arm64; then
  linux_arch=
  linux_arm=$(file linux-arm64 "      ")
else
  linux_arch="    depends_on arch: :x86_64

    # Arm Linux is refused by depends_on above; this URL only lets brew load the formula there.
"
  linux_arm=$(file linux-x64 "      ")
fi
depends=$(jq -r --arg t "$tool" '(.[$t].depends // [])[] | "  depends_on \"anomalyco/tap/\(.)\""' "$(dirname "$0")/tools.json")
[ -z "$depends" ] || depends="
$depends
"

mkdir -p "$out"
cat > "$out/$tool.rb" <<EOF
class $class < Formula
  desc "$summary"
  homepage "$homepage"
  version "$version"
  license "MIT"
$depends
  on_macos do
    depends_on arch: :arm64

    on_arm do
$(file macos-arm64 "      ")
    end
    # Intel Macs are refused by depends_on above; this URL only lets brew load the formula there.
    on_intel do
$(file macos-arm64 "      ")
    end
  end

  on_linux do
$linux_arch    on_arm do
$linux_arm
    end
    on_intel do
$linux_intel
    end
  end

  def install
    bin.install "$tool"
    prefix.install "THIRD-PARTY-NOTICES.md" if File.exist?("THIRD-PARTY-NOTICES.md")
    prefix.install "UNICODE-LICENSE.txt" if File.exist?("UNICODE-LICENSE.txt")
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/$tool --version")
  end
end
EOF
