# ui

Headless benchmark driver over `pkg/ui` (links `ui` with `allow_ffi: true` for the package boundary; the headless workloads make no FFI calls). Every workload runs headless through
`ui.Window.headless` (and `ui.FakeShell` for projection parity) with `ui.OutlineText`, requiring no
window server or GPU device.

## Layout `size_of` pins

Checked at the start of every run (and standalone via `--check-sizes`; exits `3` on drift):

| Type | Size (bytes) | Align (bytes) |
| --- | ---: | ---: |
| `ui.Box` | 64 | 4 |
| `ui.StyleId` | 4 | 4 |
| `ui.Insets` | 20 | 4 |
| `ui.Rect` | 16 | 4 |
| `ui.Id` | 8 | 8 |
| `ui.Color` | 16 | 4 |

## Workload matrix

Each workload warms up first, then runs direct alternating (AB/BA) loops timed with
`std.sys.Clock.now()` with no `switch`/`match` dispatcher inside the timed region. Every timed
frame folds its counts and transition/pick state into an observable `sink` checksum (via
`std.u64.black_box`) emitted in both JSON and `--table` output, and `blood-dev bench-run --compare` gates
`median_ns`, `insts_per_iter`, `digest`, `sink`, `warm_allocs`, `sizes`, and row presence.

| Workload | Nodes | Shape |
| --- | ---: | --- |
| `short` | 4 | Real 4-node tree exercising layout-only `ui.Box` and interned `StyleId`s (not an early exit in a large tree). |
| `typical` | 121 | Settings/inspector screen with shared `StyleId` interning, layout-only `ui.Box` containers, tabs, sidebar, toggles, canvas meter, icon, and footer. |
| `typical_memo` | 121 | Same screen with `begin_memo`/`end_memo` around unchanged rows; paired AB/BA against `typical` with exact `(nodes, quads, runs, digest)` parity. |
| `long` | 2,505 | Scrollable 500-row list with alternating selection and scroll pans, reusing shared `StyleId`s and pre-allocated labels. |
| `adversarial` | 292 | 16-level alternating `col`/`row` nesting, 3-track grid, rounded/shadowed clipped wrapping cards, virtual list window, embedded surface slot, and alternating dirty resize/clean idle frames. |
| `noop_warm_frame` | 121 | Idle ticks on a warmed `typical` scene asserting `FrameKind.Idle` and 0 warm heap allocations/bytes. |
| `steady_hover` | 121 | Alternating pointer hover moves + `Scene.pick` on a warmed `typical` scene asserting 0 rebuilds and 0 warm heap allocations/bytes. |
| `wheel_probe_long` | `1..=8` probed | Batched (16) `ui.Input.Wheel` events over the `body` container of the `probe_long` scene (`on_input` returns `.Take`); checks `FrameKind.Idle`, no scroll move, and 0 warm heap allocations/bytes. |
| `on_input_move_long` | `1..=8` probed | Batched (16) alternating `ui.Input.Move` events over `body` (`on_input` returns `.Pass`); checks 0 rebuilds, `input_hover` stays on `body`, and 0 warm heap allocations/bytes. |
| `drag_probe_long` | `1..=8` probed | Batched (16) alternating `ui.Input.Move` events while dragging the probe shell's `grip`; checks 0 rebuilds, active drag/press on `grip`, and 0 warm heap allocations/bytes. |
| `typing_probe_long` | `1..=8` probed | Batched (4) alternating `a` and `Backspace` key events into the focused `search` field; checks the updated field value (does not gate `ok` on 0 warm heap allocations/bytes). |

Warm-frame loops are additionally enforced at runtime with `@budget(max_heap_allocs: 0)` and
`ui.Tape.run` `allocs_from(1) == 0`.

The last four rows (`wheel_probe_long`, `on_input_move_long`, `drag_probe_long`, and
`typing_probe_long`) belong to `--suite probe` (also included in `--suite all`). They wrap
the 2,505-node `long` tree in the probe shell (`shell` -> `bar` with `search` and `grip`, plus
`body` with `on_input`), call `Scene.input_with`, and record `last_probe_nodes` in `nodes`.

## Multi-shard (`k > 1`) driver rationale

Single-file microbenchmarks (`n <= 256` functions and `total_wops <= 6000`) compile as a single
codegen shard (`k = 1`) and bypass cross-shard leaf mirroring (`FnShard`). Under capped soft
`@inline` mirroring, tiny `@inline` leaves (such as `std.num.min`, `std.num.max`, or `Vec.clear`)
can inline completely in a `k = 1` microbenchmark while being evicted to out-of-line calls in a
real multi-shard binary.

`bench.ui.main` links the full `pkg/ui` frame pipeline — build, layout, style interning, text
wrapping, memo regions, hit-testing/routing, accessibility diff, projection (`ui.FakeShell`), GPU
encoding (`ui.Window.headless`), canvas, virtual lists, grids, surfaces, and `lint_layout_frame` —
so builds compile across multiple shards (`k > 1`, verified at 31 LLVM tiles: 10 `-O3`, 17 `-O1`,
4 `-O0` including 9 `-O3` code shards plus `rt`) and surface cross-shard inlining regressions
directly.

## Running

```sh
# Check, test, and lint the package
blood check bench/ui/
blood test bench/ui/
blood lint --json bench/ui/

# Build and run the benchmark binary (JSON by default, aligned table with --table)
blood build bench.ui.main -o /tmp/ui-bench
/tmp/ui-bench --check-sizes --table
/tmp/ui-bench --table
/tmp/ui-bench --suite short --iters 50 --table
/tmp/ui-bench --suite probe --table

# Run through the unified benchmark runner
blood-dev bench-run --dry-run --suite ui
blood-dev bench-run --suite ui --blood blood --out bench/out/ui.json
```

### Inspecting shard counts and out-of-line tiny leaf calls

```sh
# Trace multi-shard LLVM codegen batches (keep symbols for disassembly checks)
BLOOD_LIBLLVM_TRACE=1 blood build --release --symbols bench.ui.main -o /tmp/ui-bench 2>&1 | head -n 40

# Or inspect disassembled functions directly via blood profile
blood profile bench.ui.main --release --fn bench.ui --asm

# Check for unexpected out-of-line calls to tiny `@inline` leaves
objdump -d /tmp/ui-bench | grep -E 'call.*(std\.num\.(min|max)|Vec\.clear)' || true
# On macOS:
otool -tV /tmp/ui-bench | grep -E 'bl.*(std\.num\.(min|max)|Vec\.clear)' || true
```
