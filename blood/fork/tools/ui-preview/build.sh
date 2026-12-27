#!/usr/bin/env bash
# Stage one ordinary Slab App with `pkg/ui/web`'s browser host, outside the project's store.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
view="${1:-$here/switches.blood}"
out="${2:-$root/target/ui-preview}"
blood="${BLOOD:-blood}"
stage="$root/.blood/ui-preview"
mkdir -p "$stage/pkg/preview" "$out"

sha256() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$@"
    else
        sha256sum "$@"
    fi
}

libs=(std pkg/verify pkg/abi pkg/color pkg/gpu pkg/motion pkg/ui)
for lib in "${libs[@]}"; do
    rsync -ac --delete "$root/$lib/" "$stage/$lib/"
done
for d in "$stage/pkg"/*; do
    [[ -d "$d" ]] || continue
    base="${d##*/}"
    [[ "$base" == "preview" || " ${libs[*]} " == *" pkg/$base "* ]] || rm -rf -- "$d"
done
printf 'Workspace { members: [%s, %s, %s] }\n' \
    '"std", "pkg/verify", "pkg/abi", "pkg/color", "pkg/gpu", "pkg/motion", "pkg/ui"' \
    '"pkg/ui/tokens", "pkg/ui/authority", "pkg/ui/doc", "pkg/ui/handoff", "pkg/ui/render_plan"' \
    '"pkg/ui/web", "pkg/preview"' > "$stage/workspace.blood"
cp "$here/"{frame,package}.blood "$stage/pkg/preview/"
cp "$view" "$stage/pkg/preview/view.blood"
(
    cd "$stage"
    export BLOOD_STD_STORE=0
    # A host edit or a return to a recent view doesn't need another link.
    # Hash bytes, not mtimes. Include filenames, the compiler and the recipe.
    mkdir -p modules
    key=$(
        {
            sha256 "$(command -v "$blood")" "$here/build.sh" workspace.blood
            printf 'lto=%s\0no_lto=%s\0cpu=%s\n' "${BLOOD_LTO:-}" "${BLOOD_NO_LTO:-}" "${BLOOD_CPU:-}"
            find std pkg -type f ! -path 'pkg/ui/web/js/*' -print0 | LC_ALL=C sort -z | xargs -0 bash -c 'if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$@"; else sha256sum "$@"; fi' _
        } | sha256 | cut -d' ' -f1
    )
    if [[ -f "modules/$key.wasm" ]]; then
        cp "modules/$key.wasm" surface.wasm
        printf 'preview: reused identical Wasm inputs\n'
        exit 0
    fi
    deps_hash=$(
        {
            cat workspace.blood std/package.blood
            find pkg -maxdepth 3 -name package.blood -print0 | LC_ALL=C sort -z | xargs -0 cat
        } | sha256 | cut -d' ' -f1
    )
    if [[ ! -f .loaded ]] || [[ "$(cat .loaded)" != "$deps_hash" ]]; then
        "$blood" --db db load .
        printf '%s\n' "$deps_hash" > .loaded
    fi
    "$blood" --db db build preview --cdylib --target wasm32-unknown-unknown -o surface.wasm
    cp surface.wasm "modules/$key.tmp"
    mv "modules/$key.tmp" "modules/$key.wasm"
    # Content-hash filenames only. Bound scratch to the eight latest builds.
    ls -t modules/*.wasm | tail -n +9 | while read -r old; do rm -f "$old"; done
)
cp "$root/pkg/ui/web/js/"{abi.js,trap.js,host.js,window.js,render.js,editor.js} "$stage/surface.wasm" "$out/"
if [[ "$view" -ef "$here/switches.blood" ]]; then
    cp "$here/index.html" "$out/"
else
    # Custom views need no sample-specific markup or JavaScript.
    height="${PREVIEW_HEIGHT:-320}"
    [[ "$height" =~ ^[1-9][0-9]*$ ]] || { printf 'PREVIEW_HEIGHT must be positive\n' >&2; exit 1; }
    sed -e '/data-example/d' -e "s/data-height=\"134\"/data-height=\"$height\"/" "$here/index.html" > "$out/index.html"
fi
cp "$stage/pkg/ui/linux/shaders.wgsl.inc" "$out/ui.wgsl"
cp "$view" "$out/view.txt"