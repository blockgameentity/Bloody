# Review of `t3/title-runtime-mmap-hotpath` (9f144105), 2026-12-22

Code reading only. **No test ran**: the one run waited for a build slot (9 GiB free, 10 needed) until its
10-minute limit. `xmem/alias_review_tests.rs` has never been compiled.

To prove: `.swarm/slot cargo nextest run -p victory-hle xmem --no-fail-fast`. Expected, not observed:
`runs_path_two_maps_of_one_destination_agree` fails, the other two review tests and the existing ones pass.

Finding: two `map_alias` calls on one destination are no longer serialised, so books and kernel can
disagree until the range is mapped again (`alias_map.rs:105-108`, `:137-140`). Needs the title to remap one
destination from two threads at once. Not judged a merge blocker.

## Outcome

Confirmed and fixed on `t3/title-runtime-mmap-hotpath` (`xmem/dest_lock.rs`); all three tests pass. See
`title-code-2026-12-22.md`.
