# Blood homepage

From this directory, with the four Wasm files in `./wasm-bin/`, run:

```sh
bun build.ts
bun test
bun watch.ts
```

Serve `./dist/assets` and open `/`. The page keeps the reader's sound choice. `MUTE=1 bun build.ts` starts it muted. Try
`/?derive=soa#meta` to drag a star. `watch.ts` runs `build.ts` with `WATCH=1` to inject `reload.js` and write `build.txt`; a one-shot `bun build.ts` omits both so the page does not poll.

`build.ts` also renders the whole page into `index.html` (`prerender.tsx`), so people and
agents that never run the script can read it. `entry.tsx` then swaps in the live page. A
component that reads the browser while rendering breaks the build: read it in an effect.

The build is self-contained (`vendor/landing-base/`, `vendor/ui-web-js/`, and `wasm-bin/`) and fetches pinned benchmark receipts from public `anomalyco/blood-benchmarks` with SHA-256 verification.
Edit the files here. The build copies `vendor/landing-base/` into `./dist/home-src`
and overlays this directory. CSS updates in place. A code change
reloads the page and restores the selected tabs and scroll position.

## Rebuild the Wasm files

Run the staging commands here. Transfer each staged directory to a build
worker with `wasm-ld`. From the root of each staged directory, run
`BLOOD=/path/to/blood sh build.sh compile` with a Blood compiler matching the
staged sources (the table records the historical compiler versions that built
the checked-in `wasm-bin/*.wasm` files; those versions are not tagged in this
repository). Copy the resulting file back to `./wasm-bin/`. The watcher picks up
new bytes.

| Stage | Staged directory | Checked-in build | Output |
| --- | --- | --- | --- |
| `sh airlock/build.sh stage` | `./dist/airlock-build` | 0.0.16 | `airlock.wasm` |
| `sh derive/build.sh stage` | `./dist/derive-build` | 0.0.17 | `derived.wasm` |
| `sh universe/build.sh stage` | `./dist/universe-build` | 0.0.17 | `universe.wasm` |

The derive build archives library sources from `REV` (default `HEAD`) for `Star.SoA` and the generated
HTTP client. Rebuild it after changing the four examples or `Refinements.blood`.
`llms.txt` links each example to its source and corresponding test. The Bun
tests exercise the generated columns, optional JSON field, CLI defaults,
URL encoding and all 256 month inputs.

The airlock module runs the checker, byte search and liquid.
Its build runs the Blood tests before compiling to Wasm. The tests cover
the interlock, out-of-range search bytes and grain motion. The Bun tests
replay the witness, search for all 256 bytes at lengths 0 through 130 and
check that the liquid drifts, gathers on hold and carries on after release.

In the finale each fluid particle carries five grains, or two on narrow
screens. Neighbouring grains push apart. WebGL2 lights each square at its
moving center and stretches it along the current. The caption counts fluid
particles.

For the Rust comparison, run on an AVX2-capable x86-64 Linux worker:

```sh
rustc --edition 2024 --crate-name comparison --test comparison.rs.txt -o comparison
./comparison
```

The effects and concurrency graphics illustrate the checked examples.
The compilation diagram models how an edit reaches callers and tests. The generated test
shows the recorded failure and its recorded minimum.

## Rebuild the drum machine

The page runs `Beat.blood`, a real `pkg/ui` app compiled to WebAssembly alongside
`BeatSound.blood`, which synthesizes every drum, bass, and tick voice in pure
Blood using `pkg/audio` (`audio.sfx.Track`). Inside Blood, `Beat.blood` draws
three complete windows (web, macOS, Linux) around one shared state and a grid of
halftone-printed drums (kick, snare, hat, bass) drawn through `v.canvas_static`.
`build.ts` extracts the `match s.os` dispatch and `on` handler from `Beat.blood`
(enforcing at most 49 characters per line), copies the vendored `ui.web` JavaScript
from `vendor/ui-web-js/pkg`, rewrites its monospace font stack to match the page, exposes the
module's exports so `BeatSfx.ts` can pull rendered samples from the same Wasm
instance, and copies `beat-still.png` (1000×704 fallback of the paused dark web
window). `Ui.tsx` paints `frame.strokes` via `drawInk` batched by ink colour,
uses `requestAnimationFrame` for short `wakeup.at` deadlines, and resizes the
live surface between 500×352 and 360×352 at the 440 px container breakpoint. Put
`beat-ui.wasm` beside the other Wasm
modules before running the site build.

Run this from here on a Linux build worker with Blood and `wasm-ld` (set `REV` to archive a specific commit or tag; defaults to `HEAD`). Keep `vendor/ui-web-js/pkg/ui/web/js` ABI-compatible with `REV`, and re-check `Ui.tsx` and the rewrites in `build.ts` if you refresh it:

```sh
set -eu
rev=${REV:-HEAD}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git -C .. archive -- "$rev" std pkg/verify pkg/abi pkg/color pkg/gpu pkg/motion pkg/ui \
  pkg/audio tools/ui-preview > "$stage/source.tar"
tar -xf "$stage/source.tar" -C "$stage"
rm "$stage/source.tar"
mkdir -p "$stage/pkg/preview" ./wasm-bin
cp Beat.blood BeatSound.blood Ui.blood "$stage/pkg/preview/"
(
  cd "$stage"
  export BLOOD_STD_STORE=0
  cat >pkg/preview/package.blood <<'EOF'
Package {
    name: "preview"
    caps: []
    deps: [
        Dep { name: "ui", source: .Path { path: "../ui" }, allow_ffi: true },
        Dep { name: "ui.web", source: .Path { path: "../ui/web" } },
        Dep { name: "audio", source: .Path { path: "../audio" } },
        Dep { name: "audio.sfx", source: .Path { path: "../audio/sfx" } },
    ]
    ffi: Ffi { symbols: ["open_surface", "close_surface", "step_surface", "edit_surface", "read_surface_*", "beat_voice_frames", "render_beat_voice"] }
}
EOF
  # Qualify the message type in the generic preview exports. Leave the app intact.
  sed 's/\bMsg\b/ui.beat.Msg/g' tools/ui-preview/frame.blood >pkg/preview/frame.blood
  printf 'Workspace { members: [%s, %s, %s] }\n' \
    '"std", "pkg/verify", "pkg/abi", "pkg/color", "pkg/gpu", "pkg/motion", "pkg/ui"' \
    '"pkg/ui/tokens", "pkg/ui/authority", "pkg/ui/doc", "pkg/ui/handoff", "pkg/ui/render_plan"' \
    '"pkg/ui/web", "pkg/audio", "pkg/audio/sfx", "pkg/preview"' >workspace.blood
  blood load --stage-only .
  blood --read-only-store check pkg/preview/Ui.blood pkg/preview/BeatSound.blood pkg/preview/frame.blood
  blood --read-only-store build preview --cdylib --target wasm32-unknown-unknown -o beat.wasm
)
cp "$stage/beat.wasm" ./wasm-bin/beat-ui.wasm
```

## Check the preview

Switch from JSON to HTTP and back before the first transition ends. The camera
should turn around without a jump, and the `@derive` prefix should stay still. Copy a selection across the declaration
and body. Only the selected example should appear. With reduced motion,
code fades in place and the benchmark chart shows the final values.

`timings.ts` pins the `anomalyco/blood-benchmarks` receipts by commit and
SHA-256, checks parity, lock, hardware, run count (`>= 10`), interleaved order
(`ABBA`/`random`), `0 < max_load <= 0.5`, and both time and CPU-cycle verdicts,
caches them outside the served directory, and writes `results.json`.
A receipt whose command repeats the work has a pass pattern, and its median
wall time is divided by that count. The `size` tab
reads gzipped module byte counts from `wasm-sizes.json`. Check workload, flags,
parity, rival and losses before changing a pin.

The chart reserves space for the tallest result. Keep the same WebGL program
and section height across benchmark tabs. The song uses all six stems.
Before publication, check the installer, skill and benchmark links from a signed-out browser.
The pinned receipts live in the public `anomalyco/blood-benchmarks` repository.
