# Paired A/B inside one load (branch `t3/paired-soak-measurements`)

Flags and how to read the output: AGENTS.md, soak flags table (`--ab-variants`, `--ab-switches`). Off by
default; off costs one atomic or `OnceLock` load at each hook. No ms/frame change by itself: it replaces
separate loads (which differ 10-50 %) with pairs a few seconds apart.

## How the pairing holds

- Schedule: `0 1..n n..1 0` in blocks, so drift of the scene cancels within a cycle. Statistics: `ln(b/a)` per
  cycle, Student t 95 % interval, 8 pairs minimum.
- Variants: the arm is chosen by frame (blocks of 4 frames), fixed per command list from its first
  bind to its reset. Labels are exact (one pipeline handle per arm). The cycle of a timestamp is found from the
  record-time frame walking back to the last frame that had the arm: right while recording lags the bind by
  under 2 blocks (8 frames).
- Switches: flipped at a present; each recording thread takes the value at its next list reset (submission
  threads at a submission) and holds it. Frames around a flip can be mixed; the 5 settle frames are not measured.
- Keyed variants are warmed per side before the load; an unwarmed arm runs the base and is named in a note.

## CPU-proved (unit tests)

Scheduler balance; paired statistics on synthetic data (a 5 % difference found, none claimed for none); list
latch and thread latch; fallback counting; interval tagging including a late record; refusal of unsafe and
unkeyed switches; report section, json, `--vs`.

## Not proved: the first live run must confirm

1. `ab            v1 ...` rows appear with both interval counts non-zero and about equal; no "not warmed" note.
2. `in-run A/B: a variant pipeline was refused` is absent from the log.
3. Variant driver compiles run on a worker during the load: check they end before the measured part.
4. Switch rows: `frame` present, `pairs` >= 8, `crit *` rows present with `VICTORY_CRIT_PATH=1`.
5. A null run (a switch set to its own default) reads `not told apart`. Do this once: it is the noise floor
   and would show a bias of the schedule.
6. Each listed switch is safe to flip live: an audit by reading, not by a run.

## Limits

- `VICTORY_WG_FOLD` sibling handles are not tagged. The
  non-async compile path (`VICTORY_ASYNC_PIPELINES=0`) has no variants.
- A list recorded by another thread than the one that reset it reads the newest switch value.
- A switch that only matters on threads that never reset a list flips at once (stamp workers).

## Graphics pipelines (2026-12-26, CPU-proved only, never run on a device)

A listed hash may be a vertex, mesh or pixel program. `pipeline/vulkan/ab_arm.rs` runs behind the bind the run makes
anyway: the base's keys, warm-book lines, waits and prefetch are those of a run without the A/B, and the arm's
pipelines live in a table of their own.

- **An arm's shader** is the title's with the module of the arm's folder and a hash of its own (`pipeline/ab_shader.rs`,
  as a quad-masked twin is), so its GPL parts and pipelines are others. The parts its warm built answer them from the
  binary store, which is keyed by what the driver compiles. Masked twins and dual-source variants have arms too.
- **A row** is one pipeline: `<mesh>+<pixel>@<key>`. The same programs in two passes are two rows.
- **Falls back to the base, counted:** still compiling (also while only one of the two has its optimised relink), module
  not warmed, same module, refused with its reason. A base that is not made drops its draws as before.
- **Refused** (`ab/interface.rs`): a pixel input the swapped pair leaves unwritten and the base pair does not; other
  colour outputs; other vertex attributes; the compute fallback of mesh programs.
- **The arm travels with the list** (`draw_state::State::ab_frame`): a submission binds again at each pass opening on
  another thread, and takes the arm the list was recorded with.
- `VICTORY_BIND_KEY_CACHE=1` has no effect while variants are on.

Limits: a pipeline made whole (`VICTORY_GPL=0`) with one listed stage of two that the switch changes is a mix no warm
built, so it compiles during the run (list both). The driver overlaps draws, so ms/bind is attribution between
completions; arms alternate in the same places, so the ratio holds, but it is not the saving in frame time.

First run: a null check is any row whose switch changes nothing (`same module as the base`). Expect both interval counts
of a row about equal, and no `still compiling` growth after the first half minute.

```sh
scripts/load --warm ab-gfx -- --for 240 --ab-variants 'VICTORY_RESOLVE_BATCH=1' \
  --ab-hashes af41f5f825a9a42f,3e15e6530c6fa914,155208331182899f,11bde1439fd98505
scripts/load --warm ab-kill -- --for 240 --ab-variants 'VICTORY_RESOLVE_BATCH=all,VICTORY_QUAD_KILL=1' \
  --ab-hashes 000d0757f026318b,3e15e6530c6fa914
```

## Tests run (after merging `main`, through the swarm slot)

- `victory-core ab::` 10 passed; `victory-gpu` (ab, compute, bind_facts, gpu_time, ch, drop_fast, room_cache,
  prefetch filter) 55 passed; `victory-shaders` (key_audit, fast_cache, variant) 14 passed.
- `victory-harness` 448 tests: 447 passed, 1 failed (a wrong pair count in the new report test), fixed; the
  3 `inrun` tests then passed. The rest of the harness suite was not rerun after that one-number test edit.

## First run

A null arm (`VICTORY_BIND_FACTS=1`, its default) beside one real switch, short blocks so 8 cycles fit:

```sh
scripts/shell cargo build --release -p victory -p victory-harness
scripts/load --warm ab-first -- --for 240 --ab-switch-block 20 \
  --ab-switches 'VICTORY_BIND_FACTS=1,VICTORY_CH_PARAMS_ONCE=0'
```

Then `rg '^ab ' target/loop/ab-first/report.txt`. `s1` (the null arm) must read `not told apart`.

## Totals are the result (2026-12-26)

`ab total`, `ab family` and `ab total frame` (`victory-harness/src/inrun_total.rs`) sum a cycle before they compare the arms. Time that
overlap moves between two programs stays inside the sum; a program's own row can be wrong by 10 % either way. The change is the 20 % trimmed
mean of the cycles' differences in ms/frame with Yuen's interval (`stats::change`). The run file's `frame` lines
(`victory-gpu/src/ab/frames.rs`) hold the busy time of the graphics queue per cycle and arm, the first frame of each arm left out.
