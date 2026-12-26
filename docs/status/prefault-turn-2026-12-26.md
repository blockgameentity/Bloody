# `dispatch.roots` bursts (2026-12-26)

**Cause: a diagnostic of ours, not a lock, a page fault or an import.** `scripts/load` names kernels in
`VICTORY_PLACEMENT_KERNELS`, `name:smh_sim` (the hair solver) among them. For every dispatch of a named kernel
`list/roots/scratch_audit.rs::after_flush` walks up to 64 slots of each root table (`vram_shadow::audit::view`) on the
recording thread. A burst is one job thread recording 2,000-3,500 such dispatches in a frame, not one slow call.

Critical-path recordings, thread-frames with at least 1,500 dispatches (`dispatch.roots`, family 83):

| run | views audited | thread-frames | us a dispatch, p50 | max | over 19 ms | worst |
|---|---|---|---|---|---|---|
| w309 | 5,166,558 | 18 | 8.47 | | 13 | 47.6 ms |
| w313 | 4,731,822 | 16 | 9.60 | | 13 | 56.6 ms |
| w314, no named kernels | 0 | 18 | 1.57 | 6.54 | 1 | 19.6 ms |

- Ruled out: the slice ring (skips, waits, forced and overwrites all 0), and a shared lock or generation (w309 at +75.2 s: one
  thread paid 0.89 us a dispatch while another paid 13.18 us in the same 12.7 ms).
- **Fix:** `scripts/load` sets `VICTORY_SHADOW_AUDIT_EVERY=0`. `=1` on its command line brings the `shadow-audit|` lines back.
- Runs before this carry the cost: a comparison across the change flatters the newer run.
- Inferred, not read: that the burst lists are hair kernels (the recordings hold no hashes). One control run only, and it also had
  `VICTORY_GPU_TIMESTAMPS=submit`. Not explained: the up to 6.5 us a dispatch left in w314. No load has run with the fix.
