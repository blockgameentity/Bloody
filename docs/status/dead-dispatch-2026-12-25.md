# Dispatches that cannot run leave the hook at once (`VICTORY_DEAD_DISPATCH`, default on, 2026-12-25)

About 1.7 M dispatches of a 100 s load are of programs that are off by policy (ray tracing, the BVH builder). Each walked the whole
dispatch hook (tables, taint, tile and shadow notes) and then recorded nothing. `taint::dead` marks the list when such a program is bound
(`quick::set_dead`), and `dispatch` / `execute_indirect` return before the walk. A rebind clears the mark. A bind that is only *pending*
(the pipeline is still being made) is not dead: its outputs must be tainted.

Proof on the CPU: `list/dead_dispatch_tests.rs`, 24 random streams, every dispatch that may run reads the same root words with the switch
on and off. Whole crate: 2306 tests.

w288 (`scripts/load`, no Xid, SPEED VOID: ~4 GB of the game in swap), against w287:

| | w287 | w288 |
|---|---|---|
| `execute_indirect` hook on the critical path | 3.95 ms | 2.03 ms |
| all job hooks on the critical path | 17.4 ms | 15.5 ms |
| compute hook calls | 5.56 M | 3.93 M |
| GPU wait on the critical path | 9.2 ms | 10.3 ms |
| frame at the same scene (`scripts/scene-diff`) | | -0.5 % (noise) |

**No gain in frame time.** The time moved into waiting for the GPU: from here a cut on the recording threads does not shorten this scene.
