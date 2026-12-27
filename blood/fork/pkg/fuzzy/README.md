# fuzzy

A scored Smith-Waterman fuzzy matcher and ranker for pickers, in pure Blood: no capabilities, no FFI,
no `unsafe`, and no allocation per candidate once a `Matcher` is warm.

## Quick start

```blood
let m = fuzzy.Matcher.new(.Smart)
let hit = m.match_indices(needle, hay)
let top = m.rank_lines("foo bar", lines, 20, .Fuzzy)
```

## API

Types: `CaseMode { Smart, Sensitive, Insensitive }`, `CaseFold { Sensitive, Fold }`,
`QueryMode { Fuzzy, Exact }`, `Match { score: i64, positions: Vec<u64> }`, `Ranked { index: u64,
score: i64 }`, `Matcher { mode: CaseMode, /* private */ }`. Constructor `Matcher.new(mode)` and methods on `mut m: Matcher`: `score_only(needle, hay) -> Option<i64>`, `match_indices(needle, hay) ->
Option<Match>`, `rank_lines(query, lines, limit: u64, mode) -> Vec<Ranked>`; bytes `[u8]`, text
`str`/`[str]`.

Also public - Core: `ByteSpan, fold_of, is_subseq, Matcher.score_only_folded,
Matcher.match_indices_folded_into`; Query: `TermKind, Term, Anchor, QueryToken, next_query_token,
parse_query_token, parse_terms, AnchorSlot, AnchorSlot.new, Matcher.anchored_span,
Matcher.anchored_score, exact_at, anchored`; hot path (bfzf): `MatchGoal, ScanHit,
Matcher.scan_ascii_records, Matcher.score_ascii_window, Matcher.score_ascii_from, has_ascii_sk, requires_non_ascii,
non_ascii_folds, boundary_after_u8, byte_skip_rank, line_start_back`.

- `score_only` reuses scratch; `match_indices` adds strictly increasing haystack byte
  offsets, copying only its `Vec`; cross-width Unicode simple-fold matches emit every matched scalar
  byte (weights keyed to needle byte width). `match_indices_folded_into` appends to `out` without
  clearing (untouched on `None`), returning score.
- `rank_lines`: all whitespace terms must match, scores add; order score desc, shorter line, input
  order; `limit` best `limit` (`0` all); empty query keeps all, shorter first. `Exact` =
  `fzf --exact` (plain words substrings; `Fuzzy` fuzzy). `Smart` folds (ASCII fast or Unicode simple)
  if needle has no uppercase ASCII/Unicode scalar.
- `Anchor` matches exact byte/UTF-8 positions incl. cross-width folds `ſ`/`s`, `K`/`k`.
  `Anchor.Exact`/`Boundary` and anchored helpers give earliest match, not highest. `exact_at`,
  `anchored`, `anchored_span`, `anchored_score` return `None` on empty/absent needle; `next_query_token` and
  `parse_query_token` return `None` on empty (`parse_terms` returns an empty `Vec<Term>`). Reuse one `AnchorSlot` per needle.
- `score_ascii_window` requires `start<=end<=text.len`, `start+64<=text.len`, `end-start<64`.
  `score_ascii_window`/`from` fall back to Unicode for non-ASCII needle or cross-width `'s'`/`'k'`
  fold (`Exists` streams zero-allocation, `.Some(0)`). `score_ascii_from` checks `hay[first]`, `None`
  if `first>=hay.len` (non-empty), `.Some(0)` for empty even if `first>hay.len`.

Per-term syntax matches `fzf`: `'exact` substring, `'boundary'` exact (bounded by edges or scalars
outside Unicode L | N; `_` is boundary), `^prefix`, `suffix$`, `^whole$`, `!foo` inverse-exact, `!'foo` inverse-fuzzy, else fuzzy.
Trailing `$` strips from multi-byte terms before quote checks; paired quotes select boundary only when
`len > 2` before exactness inversion (`''` literal `'`; `'foo'`/`!'foo'` boundary even under
`Exact`/`!`); lone leading `'` flips default exactness (under `Exact`, `'foo` is fuzzy, while `!foo` stays inverse-exact and `!'foo` inverse-fuzzy). Only `\ ` decodes to ASCII space; `\t`, `\|`, and trailing `\` stay literal, while raw ASCII tab/newline/form-feed/CR separate terms.
Like `fzf`, `rank_lines` trims leading Unicode `White_Space` for `^` and trailing for `$`;
whitespace at the start or end of a term disables trimming only on that edge (so `^foo\ $` still
trims leading whitespace). Tie-breaking still uses the raw line length, and `Anchor` helpers stay
untrimmed.

## How it scores

- **Scoring.** Forward/backward scans prefilter; a two-state Gotoh DP over `[first, last]`
  is exact within 256 needle / 4096 window bytes or decoded units. Above caps, two greedy passes
  (earliest/latest starts) keep the higher score; results are approximate, not optimal. Bonuses
  favor boundaries, consecutive matches and anchors; gaps and case folds penalize; nothing before
  the first match is charged.

Run tests with `blood test pkg/fuzzy/`. Picker: [`apps/bfzf`](../../apps/bfzf/README.md).
