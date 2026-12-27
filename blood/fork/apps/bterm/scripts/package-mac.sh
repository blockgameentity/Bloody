#!/usr/bin/env bash
# Build, bundle, sign, verify, and optionally install `Blood Terminal.app` on macOS.
#
# Usage:
#   bash apps/bterm/scripts/package-mac.sh [OPTIONS]
#
# Options:
#   --dev                  Build `Blood Terminal Dev.app` (com.anomaly.blood-terminal.dev)
#   --release              Require timestamped hardened-runtime signing (no ad-hoc/dev fallback)
#   --no-build             Reuse the existing staged binary at `<out>/bterm.stage`
#   --stage-only <bin> <app.app>  Package an already-built binary into `<app.app>` without compiling
#   --unsigned             Skip codesign (disallowed with --release; also reads BTERM_UNSIGNED=1)
#   --install [DIR]        Copy the verified bundle into DIR (default: /Applications) and register
#   --update-bin <path>    Atomically install a standalone signed copy of the binary at <path>
#   --out <dir>            Output staging directory (default: `<repo>/target/bterm-mac`)
#   --blood <path>         Blood compiler binary (default: BLOOD env, `blood` on PATH, or
#                          `~/.blood/toolchains/<tag>/blood` from `.github/release/seed.json`)
#   --db <dir>             Blood store directory (default: `<out>/store`)
#   --id <bundle-id>       Override CFBundleIdentifier (also reads BTERM_BUNDLE_ID)
#   --version <ver>        Override CFBundleShortVersionString (default: 0.1.0; BTERM_VERSION)
#   --build-number <n>     Override CFBundleVersion (default: 1; BTERM_BUILD_NUMBER)
#   --sign-id <identity>   Override codesign identity (also reads BTERM_SIGN_ID)
#   -h, --help             Print this usage message
set -euo pipefail

CALLER_PWD="$(pwd -P)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
APP_SRC_DIR="$(cd "$SCRIPT_DIR/.." && pwd -P)"
REPO_ROOT="$(cd "$APP_SRC_DIR/../.." && pwd -P)"

die() {
  printf 'package-mac.sh: %s\n' "$*" >&2
  exit "${DIE_CODE:-1}"
}

die_usage() {
  DIE_CODE=2 die "$*"
}

require_nonempty() {
  local flag="$1" val="$2"
  [[ -n "$val" ]] || die_usage "$flag requires a non-empty value"
}

abs_path() {
  local p="$1"
  if [[ "$p" == /* ]]; then
    printf '%s\n' "$p"
  else
    printf '%s/%s\n' "$CALLER_PWD" "$p"
  fi
}

validate_app_dest() {
  local p="$1" label="$2" base
  [[ -n "$p" ]] || die_usage "$label must be non-empty"
  [[ "$p" != "/" && "$p" != */ ]] || die_usage "$label must name a .app bundle, not a directory with trailing slash: $p"
  base="$(basename "$p")"
  [[ "$base" == *.app && "$base" != ".app" ]] || die_usage "$label must end in .app: $p"
  if [[ -e "$p" || -L "$p" ]]; then
    [[ -d "$p" && ! -L "$p" ]] || die_usage "$label exists and is not an .app directory: $p"
  fi
}

DEV_MODE=0
RELEASE_MODE=0
DO_BUILD=1
UNSIGNED="${BTERM_UNSIGNED:-0}"
STAGE_ONLY=0
STAGE_BIN=""
STAGE_APP=""
DO_INSTALL=0
INSTALL_DIR="/Applications"
UPDATE_BIN=""
OUT_DIR="$REPO_ROOT/target/bterm-mac"
BLOOD_BIN="${BLOOD:-}"
DB_DIR=""
BUNDLE_ID_OVERRIDE="${BTERM_BUNDLE_ID:-}"
APP_VERSION="${BTERM_VERSION:-0.1.0}"
BUILD_NUMBER="${BTERM_BUILD_NUMBER:-1}"
SIGN_ID="${BTERM_SIGN_ID:-}"
MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev) DEV_MODE=1; shift ;;
    --release) RELEASE_MODE=1; shift ;;
    --no-build) DO_BUILD=0; shift ;;
    --unsigned) UNSIGNED=1; shift ;;
    --stage-only)
      [[ $# -ge 3 ]] || die_usage "--stage-only requires <bin> <app.app>"
      require_nonempty "--stage-only <bin>" "$2"
      require_nonempty "--stage-only <app.app>" "$3"
      STAGE_ONLY=1; DO_BUILD=0; STAGE_BIN="$2"; STAGE_APP="$3"; shift 3 ;;
    --install)
      DO_INSTALL=1
      if [[ $# -ge 2 && "$2" != -* ]]; then
        require_nonempty "--install" "$2"
        INSTALL_DIR="$2"; shift 2
      else
        shift
      fi ;;
    --update-bin)
      [[ $# -ge 2 ]] || die_usage "missing value for --update-bin"
      require_nonempty "--update-bin" "$2"
      UPDATE_BIN="$2"; shift 2 ;;
    --out)
      [[ $# -ge 2 ]] || die_usage "missing value for --out"
      require_nonempty "--out" "$2"
      OUT_DIR="$2"; shift 2 ;;
    --blood)
      [[ $# -ge 2 ]] || die_usage "missing value for --blood"
      require_nonempty "--blood" "$2"
      BLOOD_BIN="$2"; shift 2 ;;
    --db)
      [[ $# -ge 2 ]] || die_usage "missing value for --db"
      require_nonempty "--db" "$2"
      DB_DIR="$2"; shift 2 ;;
    --id)
      [[ $# -ge 2 ]] || die_usage "missing value for --id"
      require_nonempty "--id" "$2"
      BUNDLE_ID_OVERRIDE="$2"; shift 2 ;;
    --version)
      [[ $# -ge 2 ]] || die_usage "missing value for --version"
      require_nonempty "--version" "$2"
      APP_VERSION="$2"; shift 2 ;;
    --build-number)
      [[ $# -ge 2 ]] || die_usage "missing value for --build-number"
      require_nonempty "--build-number" "$2"
      BUILD_NUMBER="$2"; shift 2 ;;
    --sign-id)
      [[ $# -ge 2 ]] || die_usage "missing value for --sign-id"
      require_nonempty "--sign-id" "$2"
      SIGN_ID="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)
      die_usage "unknown flag: $1" ;;
  esac
done

[[ "$(uname -s)" == "Darwin" ]] || die "macOS (Darwin) is required to build Blood Terminal.app"
[[ "$DEV_MODE" == "1" && "$RELEASE_MODE" == "1" ]] && die_usage "--dev and --release are mutually exclusive"
[[ "$STAGE_ONLY" == "1" && ( "$DO_INSTALL" == "1" || -n "$UPDATE_BIN" ) ]] && die_usage "--stage-only cannot be combined with --install or --update-bin"
[[ "$RELEASE_MODE" == "1" && "$UNSIGNED" == "1" ]] && die_usage "--release cannot be combined with --unsigned"
[[ "$RELEASE_MODE" == "1" && "$SIGN_ID" == "-" ]] && die_usage "--release cannot use ad-hoc signing (--sign-id -)"

if [[ "$DEV_MODE" == "1" ]]; then
  DISPLAY_NAME="Blood Terminal Dev"
  BUNDLE_NAME="Blood Terminal Dev.app"
  BUNDLE_ID="${BUNDLE_ID_OVERRIDE:-com.anomaly.blood-terminal.dev}"
else
  DISPLAY_NAME="Blood Terminal"
  BUNDLE_NAME="Blood Terminal.app"
  BUNDLE_ID="${BUNDLE_ID_OVERRIDE:-com.anomaly.blood-terminal}"
fi

[[ "$BUNDLE_ID" =~ ^[A-Za-z0-9.-]+$ ]] || die_usage "invalid bundle identifier: $BUNDLE_ID"
[[ "$APP_VERSION" =~ ^[0-9]+(\.[0-9]+)*(-[A-Za-z0-9.-]+)?$ ]] || die_usage "invalid version: $APP_VERSION"
[[ "$BUILD_NUMBER" =~ ^[0-9]+(\.[0-9]+)*$ ]] || die_usage "invalid build number: $BUILD_NUMBER"
[[ "$MACOSX_DEPLOYMENT_TARGET" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die_usage "invalid MACOSX_DEPLOYMENT_TARGET: $MACOSX_DEPLOYMENT_TARGET"

# Resolve caller-relative paths before any `cd`.
OUT_DIR="$(abs_path "$OUT_DIR")"
if [[ -n "$DB_DIR" ]]; then
  DB_DIR="$(abs_path "$DB_DIR")"
else
  DB_DIR="$OUT_DIR/store"
fi
if [[ "$STAGE_ONLY" == "1" ]]; then
  BIN_STAGE="$(abs_path "$STAGE_BIN")"
  APP_DIR="$(abs_path "$STAGE_APP")"
else
  BIN_STAGE="$OUT_DIR/bterm.stage"
  APP_DIR="$OUT_DIR/$BUNDLE_NAME"
fi
INSTALL_DIR="$(abs_path "$INSTALL_DIR")"
if [[ -n "$UPDATE_BIN" ]]; then
  UPDATE_BIN="$(abs_path "$UPDATE_BIN")"
  [[ ! -d "$UPDATE_BIN" ]] || die_usage "--update-bin must name a file, not a directory: $UPDATE_BIN"
fi
validate_app_dest "$APP_DIR" "output bundle path"
if [[ "$DO_INSTALL" == "1" ]]; then
  validate_app_dest "$INSTALL_DIR/$BUNDLE_NAME" "install destination"
fi

resolve_blood() {
  local cand=""
  if [[ -n "$BLOOD_BIN" ]]; then
    if [[ "$BLOOD_BIN" == */* ]]; then
      BLOOD_BIN="$(abs_path "$BLOOD_BIN")"
    else
      BLOOD_BIN="$(command -v -- "$BLOOD_BIN" 2>/dev/null || true)"
      [[ -n "$BLOOD_BIN" ]] || die "compiler not found on PATH"
      if [[ "$BLOOD_BIN" != */* ]]; then
        die "compiler not found on PATH"
      fi
      BLOOD_BIN="$(abs_path "$BLOOD_BIN")"
    fi
    [[ -f "$BLOOD_BIN" && -x "$BLOOD_BIN" ]] || die "compiler not executable: $BLOOD_BIN"
    return
  fi
  if cand="$(command -v -- blood 2>/dev/null || true)" && [[ "$cand" == */* ]]; then
    cand="$(abs_path "$cand")"
    if [[ -f "$cand" && -x "$cand" ]]; then
      BLOOD_BIN="$cand"
      return
    fi
  fi
  local seed="$REPO_ROOT/.github/release/seed.json"
  if [[ -f "$seed" ]]; then
    local tag=""
    if command -v jq >/dev/null 2>&1; then
      tag="$(jq -r '.tag // empty' "$seed" 2>/dev/null || true)"
    else
      tag="$(sed -nE 's/^[[:space:]]*"tag"[[:space:]]*:[[:space:]]*"([^"]+)"[[:space:]]*,?[[:space:]]*$/\1/p' "$seed" | head -n 1)"
    fi
    if [[ "$tag" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
      cand="$HOME/.blood/toolchains/$tag/blood"
      if [[ -f "$cand" && -x "$cand" ]]; then
        BLOOD_BIN="$cand"
        return
      fi
    fi
  fi
  die "could not locate blood compiler (pass --blood, put blood on PATH, or install the pinned toolchain)"
}

resolve_signing() {
  if [[ "$UNSIGNED" == "1" ]]; then
    SIGN_MODE="unsigned"
    SIGN_ID=""
    return
  fi
  if [[ -z "$SIGN_ID" ]]; then
    SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null | awk '/Developer ID Application:/ {print $2; exit}' || true)"
  fi
  if [[ -z "$SIGN_ID" && "$RELEASE_MODE" != "1" ]]; then
    SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null | awk '/Apple Development:/ {print $2; exit}' || true)"
  fi
  if [[ -z "$SIGN_ID" ]]; then
    if [[ "$RELEASE_MODE" == "1" ]]; then
      die "--release requires a valid Developer ID Application identity (or explicit --sign-id)"
    fi
    SIGN_MODE="adhoc"
    SIGN_ID="-"
  elif [[ "$SIGN_ID" == "-" ]]; then
    SIGN_MODE="adhoc"
  else
    SIGN_MODE="identity"
  fi
}

codesign_target() {
  local target="$1"
  if [[ "$SIGN_MODE" == "unsigned" ]]; then
    return
  elif [[ "$SIGN_MODE" == "adhoc" ]]; then
    codesign --force --sign - --identifier "$BUNDLE_ID" "$target"
  else
    local ts_flag="--timestamp=none"
    [[ "$RELEASE_MODE" == "1" ]] && ts_flag="--timestamp"
    codesign --force --options runtime "$ts_flag" --sign "$SIGN_ID" --identifier "$BUNDLE_ID" "$target"
  fi
}

CLEANUP_PATHS=()
ACTIVE_LOCK=""
RESTORE_FROM=""
RESTORE_TO=""
register_cleanup() {
  CLEANUP_PATHS+=("$1")
}
cleanup() {
  if [[ -n "$RESTORE_FROM" && -n "$RESTORE_TO" ]]; then
    if [[ -d "$RESTORE_FROM" && ! -e "$RESTORE_TO" ]]; then
      mv "$RESTORE_FROM" "$RESTORE_TO" 2>/dev/null || true
    fi
    rmdir "$(dirname "$RESTORE_FROM")" 2>/dev/null || true
  fi
  local p
  if (( ${#CLEANUP_PATHS[@]} > 0 )); then
    for p in "${CLEANUP_PATHS[@]}"; do
      [[ -n "$p" && ( -e "$p" || -L "$p" ) ]] && rm -rf "$p" || true
    done
  fi
  if [[ -n "$ACTIVE_LOCK" && -d "$ACTIVE_LOCK" ]]; then
    rmdir "$ACTIVE_LOCK" 2>/dev/null || true
  fi
}
trap cleanup EXIT

replace_bundle() {
  local src="$1" dst="$2" verify="$3" parent base lock stage tmp bak_dir bak
  parent="$(dirname "$dst")"
  base="$(basename "$dst")"
  mkdir -p "$parent"
  lock="$parent/.${base}.lock"
  local lock_err=""
  if ! lock_err="$(mkdir "$lock" 2>&1)"; then
    if [[ -e "$lock" || -L "$lock" ]]; then
      die "another package-mac.sh instance is updating $dst (lock exists: $lock)"
    fi
    die "failed to create lock directory $lock: $lock_err"
  fi
  ACTIVE_LOCK="$lock"

  stage="$(mktemp -d "$parent/.${base}.tmp.XXXXXX")"
  register_cleanup "$stage"
  tmp="$stage/$base"
  ditto "$src" "$tmp"
  if [[ "$verify" == "1" && "$SIGN_MODE" != "unsigned" ]]; then
    codesign --verify --deep --strict "$tmp"
  fi

  bak_dir=""
  bak=""
  if [[ -d "$dst" && ! -L "$dst" ]]; then
    bak_dir="$(mktemp -d "$parent/.${base}.bak.XXXXXX")"
    bak="$bak_dir/$base"
    RESTORE_FROM="$bak"
    RESTORE_TO="$dst"
    mv "$dst" "$bak"
  elif [[ -e "$dst" || -L "$dst" ]]; then
    die "destination exists and is not an .app directory: $dst"
  fi

  if ! mv "$tmp" "$dst"; then
    if [[ -n "$bak" && -d "$bak" && ! -e "$dst" ]]; then
      mv "$bak" "$dst" || true
    fi
    RESTORE_FROM=""
    RESTORE_TO=""
    [[ -n "$bak_dir" ]] && rmdir "$bak_dir" 2>/dev/null || true
    die "failed to move staged bundle into $dst"
  fi

  RESTORE_FROM=""
  RESTORE_TO=""
  if [[ -n "$bak_dir" && -d "$bak_dir" ]]; then
    rm -rf "$bak_dir"
  fi
  rm -rf "$stage"
  local done_lock="$ACTIVE_LOCK"
  ACTIVE_LOCK=""
  [[ -n "$done_lock" ]] && rmdir "$done_lock" 2>/dev/null || true
}

resolve_signing

if [[ "$DO_BUILD" == "1" ]]; then
  resolve_blood
  mkdir -p "$OUT_DIR"
  export MACOSX_DEPLOYMENT_TARGET
  if [[ ! -d "$DB_DIR" ]]; then
    (cd "$REPO_ROOT" && BLOOD_STD_STORE=0 "$BLOOD_BIN" --db "$DB_DIR" load --stage-only .)
  fi
  BUILD_ARGS=(--db "$DB_DIR" build bterm.main -o "$BIN_STAGE")
  if [[ "$DEV_MODE" == "1" ]]; then
    BUILD_ARGS=(--db "$DB_DIR" build --dev bterm.main -o "$BIN_STAGE")
  fi
  (cd "$REPO_ROOT" && BLOOD_STD_STORE=0 "$BLOOD_BIN" "${BUILD_ARGS[@]}")
elif [[ "$STAGE_ONLY" != "1" ]]; then
  mkdir -p "$OUT_DIR"
fi

[[ -f "$BIN_STAGE" && -x "$BIN_STAGE" ]] || die "missing executable compiled binary at $BIN_STAGE"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/bterm-bundle.XXXXXX")"
TMP_ICON_OUT="$(mktemp -d "${TMPDIR:-/tmp}/bterm-icon.XXXXXX")"
register_cleanup "$TMP_ROOT"
register_cleanup "$TMP_ICON_OUT"
TMP_APP="$TMP_ROOT/$BUNDLE_NAME"

mkdir -p "$TMP_APP/Contents/MacOS" "$TMP_APP/Contents/Resources"
cp -f "$BIN_STAGE" "$TMP_APP/Contents/MacOS/bterm"
chmod 0755 "$TMP_APP/Contents/MacOS/bterm"

ICON_BUNDLE="$APP_SRC_DIR/assets/AppIcon.icon"
ICON_PNG="$ICON_BUNDLE/Assets/guillotine-steel.png"
ICON_OK=0
if [[ -d "$ICON_BUNDLE" ]] && xcrun --find actool >/dev/null 2>&1; then
  ACTOOL_LOG="$TMP_ICON_OUT/actool.log"
  if xcrun actool "$ICON_BUNDLE" \
      --compile "$TMP_ICON_OUT" \
      --app-icon AppIcon \
      --enable-on-demand-resources NO \
      --development-region en \
      --target-device mac \
      --minimum-deployment-target "$MACOSX_DEPLOYMENT_TARGET" \
      --platform macosx \
      --output-partial-info-plist "$TMP_ICON_OUT/partial.plist" \
      --include-all-app-icons >"$ACTOOL_LOG" 2>&1; then
    if [[ -f "$TMP_ICON_OUT/Assets.car" ]]; then
      cp -f "$TMP_ICON_OUT/Assets.car" "$TMP_APP/Contents/Resources/Assets.car"
      ICON_OK=1
    fi
    if [[ -f "$TMP_ICON_OUT/AppIcon.icns" ]]; then
      cp -f "$TMP_ICON_OUT/AppIcon.icns" "$TMP_APP/Contents/Resources/AppIcon.icns"
      ICON_OK=1
    fi
    if [[ "$ICON_OK" != "1" ]]; then
      echo "package-mac.sh: warning: actool produced neither Assets.car nor AppIcon.icns; falling back to iconutil" >&2
      cat "$ACTOOL_LOG" >&2
    fi
  else
    echo "package-mac.sh: warning: actool failed; falling back to iconutil" >&2
    cat "$ACTOOL_LOG" >&2
  fi
fi

if [[ "$ICON_OK" != "1" ]]; then
  if [[ -f "$ICON_PNG" ]] && command -v iconutil >/dev/null 2>&1 && command -v sips >/dev/null 2>&1; then
    ICONSET="$TMP_ICON_OUT/AppIcon.iconset"
    mkdir -p "$ICONSET"
    for sz in 16 32 128 256 512; do
      sips -z "$sz" "$sz" "$ICON_PNG" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
      sz2=$((sz * 2))
      sips -z "$sz2" "$sz2" "$ICON_PNG" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
    done
    iconutil -c icns "$ICONSET" -o "$TMP_APP/Contents/Resources/AppIcon.icns"
    ICON_OK=1
  else
    echo "package-mac.sh: warning: skipping icon compilation (missing actool/iconutil or $ICON_BUNDLE)" >&2
  fi
fi

PLIST="$TMP_APP/Contents/Info.plist"
cat > "$PLIST" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleExecutable</key><string>bterm</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleIconName</key><string>AppIcon</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
</dict>
</plist>
PLIST
plutil -replace CFBundleDisplayName -string "$DISPLAY_NAME" "$PLIST"
plutil -replace CFBundleName -string "$DISPLAY_NAME" "$PLIST"
plutil -replace CFBundleIdentifier -string "$BUNDLE_ID" "$PLIST"
plutil -replace CFBundleShortVersionString -string "$APP_VERSION" "$PLIST"
plutil -replace CFBundleVersion -string "$BUILD_NUMBER" "$PLIST"
plutil -replace LSMinimumSystemVersion -string "$MACOSX_DEPLOYMENT_TARGET" "$PLIST"
plutil -lint -s "$PLIST"

codesign_target "$TMP_APP"
if [[ "$SIGN_MODE" != "unsigned" ]]; then
  codesign --verify --deep --strict "$TMP_APP"
fi

replace_bundle "$TMP_APP" "$APP_DIR" 0
SIGN_DESC="$SIGN_MODE"
[[ "$SIGN_MODE" == "identity" ]] && SIGN_DESC="identity:$SIGN_ID"
echo "packaged: $APP_DIR (id=$BUNDLE_ID, version=$APP_VERSION, sign=$SIGN_DESC)"

if [[ "$STAGE_ONLY" == "1" ]]; then
  exit 0
fi

if [[ "$DO_INSTALL" == "1" ]]; then
  DST_APP="$INSTALL_DIR/$BUNDLE_NAME"
  replace_bundle "$APP_DIR" "$DST_APP" 1
  LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
  [[ -x "$LSREG" ]] && "$LSREG" -f "$DST_APP" >/dev/null 2>&1 || true
  echo "installed: $DST_APP"
fi

if [[ -n "$UPDATE_BIN" ]]; then
  BIN_PARENT="$(dirname "$UPDATE_BIN")"
  mkdir -p "$BIN_PARENT"
  BIN_TMP="$(mktemp "$BIN_PARENT/.$(basename "$UPDATE_BIN").tmp.XXXXXX")"
  register_cleanup "$BIN_TMP"
  cp -f "$BIN_STAGE" "$BIN_TMP"
  chmod 0755 "$BIN_TMP"
  codesign_target "$BIN_TMP"
  if [[ "$SIGN_MODE" != "unsigned" ]]; then
    codesign --verify --strict "$BIN_TMP"
  fi
  mv -f "$BIN_TMP" "$UPDATE_BIN"
  echo "updated: $UPDATE_BIN"
fi