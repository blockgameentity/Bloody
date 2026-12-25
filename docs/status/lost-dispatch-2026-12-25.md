# The slab heads: a dispatch the title makes once, lost while its pipeline was reloaded (2026-12-25)

**Seen:** in about half of the loads (w240, w241, w251, w285, w287; not w283, w284, w286) one character's head is a stretched slab.

**Found with** `VICTORY_OUT_WITNESS=10c8e11b` (w288). `ped_standard_head_cs:CS_ComputeBlendshapeMappings` runs once per head and fills
a map with `buffer_atomic_swap`; entries it does not touch keep the all-ones value of the clear before. Of five maps four were right and
never changed again. The fifth (`0x7342e64bc0+6828`, frame 30203) was 1707 of 1707 words all ones ten frames later and to the end:
nothing overwrote it, the write never happened.

**Why:** the log of the same millisecond says `a title compute pipeline is being compiled hash=10c8e11b...`, for the second time in the
run. `pipeline/cold_evict.rs` drops the driver object of a pipeline that was idle for 300 frames and 15 s under memory pressure (600 and
30 s otherwise) and reloads it at the next bind, on a worker. The bind records "no pipeline" meanwhile (7 ms here), so the dispatch is
dropped. What every frame repeats recovers one frame later; this program has no next frame. All of w283-w288 compiled it twice.
Whether a head breaks depends on whether a new head arrives more than 15 s after the last one.

Others in w288's list of late binds that also run once: `smh_sim_*:CS_InitSimBuffer` (hair), `CS_SliceCopyAlignedTechnique`,
`terrain_indirection_texture:CS_RemapIndirectionMip`.

**Fix (runtime, no warm):**
- A compute pipeline a title dispatch has used is never evicted (`compute_slot.rs::evict_if_cold`). Primed ones never used still are
  (they were most of the 241 compute evictions of w288).
- `VICTORY_COMPUTE_BIND_WAIT_MS` (default 400, `0` = old; `pipeline/bind_wait.rs`): a bind of a compute pipeline that is not made yet waits
  for it. Bounded: a pipeline that outlived the limit once is not waited for again, and after 4 s of failed waits in a run (a cold cache)
  nothing waits. Counters `compute_bind_wait.{made,made_us,late,late_us,longest_us}`; `late` must be 0 on a warm cache.
  It replaces `VICTORY_PRODUCER_WAIT_MS`.
- The witness's `write` line now says `bound=true|false`.

**Refuted on the way:** a tile promotion over the page (`VICTORY_VRAM_TILES_RARE_WRITES`, kept as a guard), the tile seam path, a policy
skip of the head programs, the UAV clear.

**Draws have the same hole:** w288 dropped 3,938 binds of 935 late graphics pipelines. A submission waits 20 ms, and only for a compile a
worker is already on (`VICTORY_SUBMIT_PIPELINE_WAIT_MS`, `VICTORY_PIPE_WAIT_QUEUED`). A render the title makes once (a bake, an atlas
entry) is lost for good.

**w289 (fix on, no Xid):** all five head maps are filled (`ones=0` of 1707 / 6686 words), all bound (`bound=true`), including the one that
came 40 s after the others, which is the case that failed. `compute_bind_wait`: 27 waits, all made, 24 ms on average, longest 142 ms,
`late` 0. Compute evictions 241 -> 142 (all never used). Picture at 100 s clean. Frame 36.0 ms, `scene-diff` against w288 -5.7 %
(under the ~6 % noise floor: no claim). The load also ran `VICTORY_SUBMIT_PIPELINE_WAIT_MS=300 VICTORY_PIPE_WAIT_QUEUED=1`; what that does
for one-time draws is not shown by it, so both stay off by default.
