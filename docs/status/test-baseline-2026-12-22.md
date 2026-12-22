# Test baseline, 2026-12-22

`cargo nextest run --no-fail-fast` crate by crate, CPU only (GPU hidden), on a machine at load 50-60.
Branch `t3/test-green-baseline`, with `main` merged up to `ebe9bdf7`.

## State

Every crate passes except:

- `xtask` `policy::tests::repository_passes_policy`: **red, needs the owner's decision**. 133 violations, all
  in committed files: `images/` render dumps (commit `ecfc17f9`) and `scripts/__pycache__`, PNGs in
  `docs/status` over 640 KiB (`w223-at90.png` 19.8 MB), `.jpg`/`.tsv` there, extensionless scripts and `.c`/`.pl`
  in `scripts/`, `.frag`/`.comp` shaders, embedded SPIR-V in `*_spv.rs`. The dumps are pictures of the game.
- `victory-windows`: exit 4, it has no tests on Linux.

## Product bugs found

| where | cause |
|---|---|
| `victory-harness` `run.rs`/`soak.rs` | the exit poll (`try_wait`) reaped a tracee's ptrace stop and took it for the exit |
| `victory-hle` `user32` `tick()` | message time ran on its own clock: not `GetTickCount64`, ignored `VICTORY_SPEED` |
| `victory-core` mmap census | a thread's name was cached at first sight, often its creator's name; holders misattributed |
| `victory-gpu` xqueue labels | a label released before its memory write was visible. `main` fixed it too (`81c9c30a`); that version was kept |

The two failures noted on 2026-12-19 are gone: the `heap_sweep` SIGSEGV was a test bug (fake resource pointer,
fixed by `ed1ba357`), and the `shared_tests` flake did not reproduce in 200 runs.

## Test bugs (wall time or scheduling assumed on a loaded machine)

- critpath: "spun for N ms" was wall time, not CPU time; a recorded wait's tail bounded by 10 ms.
- `ei_phase` slow-call counts, `exec_phase` sub-step bound, `critspan` lock waiter not yet asleep.
- fence and `WaitForMultipleObjects` wake latency: fixed thresholds. Now the 10th percentile against a plain
  condvar in the same rounds; with `VICTORY_WAIT_WAKE=0` both fail.
- `pipeline::vulkan::made` grace test, `import_dedup` single flight: assumed the other thread starts in time.
- `desc_trace` cost comparison: one long run per side; now the best of alternating rounds.
- mmap census idle detector: wall time counted as cost, census started before the parked threads were parked.
- w32 readers: fixed margins between two clock reads; frame-clock lock broken by 100 ms of load.

## Not fixed (not seen to fail)

Same class, may flake: `critpath::tests_hle` short calls (20 us threshold), `record_hook` busy < 1 ms,
`import_dedup::dropped_leader_guard_*` (10 ms sleep before the drop), the other w32 frame-clock readers if
preempted 100 ms.

## Line cap

83 `.rs` files are over 600 lines; this branch adds none (`report.rs` was at 602 and was split). Largest:
`victory-gpu/src/resource.rs` 4263, `victory-shader/src/resource.rs` 3617, `gameinput.rs` 2640,
`victory-formats/src/texture.rs` 2516, `stream.rs` 2505, `victory-gpu/src/list.rs` 2265.
