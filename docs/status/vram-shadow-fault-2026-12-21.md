# VRAM shadow: an access violation on a page nobody held (w222, 2026-12-21)

Evidence: `target/loop/w222-depth-export/` (`run-1-1.log`, `report.txt`, `counters-1-1.json`). CPU-only analysis: no game load, no GPU.

## The crash

58 s into the load (01:57:37.29), `0xc0000005 (write 0xfaf145c0)` at `game_scarlett_master.exe+0x2bd416e`
(`mov [rcx+rax],edx`, element 1 of a stride-0xb0 title array at `[0x147c177d0] = 0xfaf14510`). The page lies inside
the 1 MiB range the shadows kept creating over `0xfae6a000..0xfaf6a000`: starts `0xa8e0`, `0xa2e0`, `0xa240`, `0xa840`,
`0xa730`, `0xa410`, `0xa370` (the title moves the buffer a few hundred bytes per frame), mostly `banned` /
`aborted` verdicts, then `a ban ended` for `0xa410` at 35.308, `a shadow went home start=0xa370 cause=Straddle` at
35.360, then 1.9 s of nothing in the log, then the violation. This crash site is not in any earlier run.

## What the hypothesis got right and wrong

*"Overlapping shadows of one buffer share host pages."* Right for **consecutive** shadows, wrong for live ones.
`tests_orphan::consecutive_shadows_with_other_starts_share_their_pages_and_their_counts`: `0xfae6a410+1 MiB` and
`0xfae6a370+1 MiB` have the identical interior `[0xfae6b000, 0xfaf6a000)`, so every page and every trap count (all in
the one 2 MiB bucket `0x7d7`) is shared. But `table::Snapshot::with` refuses a byte overlap, so A and B are never live
together; B can only be made once A has left the book. A page is protected per range (`mprotect` of the interior) and
counted per 64 KiB granule in 2 MiB buckets (`victory_devmem::park::Trap`); there is no per-page refcount, so any step of
A's life that lands after B's `protect` takes B's pages (and counts) with it.

## Why the fault was not answered (deduced from the code, not observed)

The SIGSEGV hook asks `Trap::on_fault_meta`: **no count in the address's 2 MiB bucket = return "not ours" at once**
(`is_watched`). A counted bucket parks the thread and the service answers: shadow (`trapping`), tiles, pool, then
`exec::serve || recent::retry`. `recent::note` is called by every shadow demotion/abort for 5 s, and `0xfaf145c0` is inside
`[0xfae6a370, 0xfaf6a370)` that went home 1.9 s earlier, so every counted-bucket route ends in "retry". The crash therefore
needs **bucket `0x7d7` at count 0 with `0xfaf14000` still closed**: a page with no holder. `devmem.trap.underflows` is 0, but it
is read at exit and a steal by one holder only shows when the real owner releases later, which it never did.

## What was found (each with a CPU proof)

1. **`unprotect` could leave pages closed (`devmem/backing.rs`).** `mprotect(RW)` stops at the first unmapped page
   (`ENOMEM`) and leaves every page after it unchanged. `vram_host::unprotect` ignored the error and released the
   counts anyway. A range closed whole whose middle the title then unmapped (or any VMA gap) ended as pages `PROT_NONE`
   with count 0, exactly the crash signature. Test `a_bare_mprotect_over_a_hole_leaves_the_pages_after_it_closed` shows the kernel
   behaviour on a real mapping. **Fix:** `orphan::open_rw`: one call as before; on failure the pages are opened one by one
   past the gap (an unmapped page is nothing to open, not an error). Counters `orphan.partial_opens`, `orphan.skipped_pages`.
2. **`TitleHost::protect_none` + the executor's second `unprotect` (`devmem/host.rs`, `victory-devmem/src/exec.rs`).** A
   failed `protect_none` gave its counts back but left the pages it had closed before failing closed; the executor then
   called `unprotect`, which opened them but **released the counts a second time**, taking another holder's counts out of
   the bucket (shadows/tiles share it). Now `protect_none` opens what it closed on failure and the executor does not
   release again (`Host::protect_none`'s contract is written on the trait).
3. **Hold is correct for the A/B hand-over.** `tests_orphan` runs the real `Life` and `Hold` against a page table and real
   `Trap` counts and enumerates every schedule of A's creator, a faulting thread descheduled between winning the abort
   and acting on it, and B's creation (shared interior): never a closed page without a count, B's pages stay closed while B
   lives, and B's demotion empties the bucket. The same model with the pre-`VICTORY_SHADOW_TRAP_ONCE` release (`once=false`)
   fails with "A's late release opened them": the model sees the old steal, so the pass is not an empty check. So the
   a-late-abort-takes-B's-pages mechanism is closed by 8cafd442; **I did not find the interleaving that produced this exact
   crash**, and say so: items 1 and 2 are real defects with the right signature, not a proof they were this run's cause.
4. **The ban/home timeline needs no overlap.** B went home 52 ms after A's creation was logged (A's creation aborted, B created
   after A left the book, then a straddling view): consistent with items above, not evidence for a live overlap.

## Containment (what a fault with no owner does now)

`devmem/orphan.rs`, hooked in `devmem::fault_ctx` (the SIGSEGV hook, async-signal-safe):

- Every call that closes pages marks their 64 KiB granules in a lock-free bitmap (4 MiB, `EVER`): `backing::protect(none)`,
  hence `vram_host::protect` / `protect_read`, `host::protect_none`, and `vram_host::reprotect` (rearm / snapshot / seam).
- A fault nobody answered in a granule we closed **and a bucket with no count** is a stray protection of ours (no holder can
  be waiting on it): the page is opened with `mprotect` and the access retried, instead of reaching the title's SEH. Counted
  `orphan.recovered` / `orphan.recover_failed`; the first 8 addresses are logged once from the counters thread.
  `VICTORY_ORPHAN_RECOVER=0` = the old access violation.
- A fault nobody answered in a **counted** bucket is only counted (`orphan.passed_closed`): a live tile may still own that page
  and opening it would lose the tile's coherence, so it stays loud.
- A granule we never closed is never touched (`the_verdict_table`, `recover_opens_only_a_noted_page_of_an_unwatched_bucket`).

Read next run: `orphan.recovered` (non-zero names the page, and says the stray protection exists), `orphan.partial_opens`
(item 1 fired), `orphan.passed_closed` (a counted bucket with an ownerless fault: the loud case, the next thing to chase),
`vram_shadow.trap_redundant_releases`.

## Tests (victory-gpu, victory-devmem; all CPU)

`devmem::orphan::tests` (5: kernel `mprotect` hole semantics, `open_rw` past a hole, verdict table, `recover` on real pages,
an unmappable page), `phys::vram_shadow::tests_orphan` (3: shared interior and the book's refusal, no orphan in any schedule,
the old release caught by the same model). Not tested on a device: the live behaviour of the recovery; `exec.rs`'s mock host
never fails `protect_none`.

## Not done

The exact interleaving of w222. The hook cannot recover a counted-bucket pass (above). A per-page ownership map (which would
make an `unprotect` leave pages another holder still needs closed) was not built: a leaked page count would then keep pages
closed with no owner, which is worse than today; the bitmap + recovery is the safe half of that idea.
