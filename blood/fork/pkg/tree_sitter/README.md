# tree_sitter

An incremental GLR parser runtime for Tree-sitter ABI 14/15 `.bstb` v2 tables, building full concrete syntax trees for navigation, folding, structural editing, and syntax highlighting. Complements `pkg/syntax`, which is a lightweight, zero-allocation, line-oriented lexer for fast coloring without a tree.

**Status:** `alpha` · `deps: []` · zero `unsafe` · zero FFI · parsing and `query_new*_with_key` are pure; `query_new` / `query_new_bytes` need `std.sys.Random`

## Quick start

```blood
fn parse_and_edit(table_bytes: [u8], old_src: [u8], new_src: [u8]) -> std.bytes.Bytes fails { tree_sitter.BadTable } {
    let lang = tree_sitter.load_language(table_bytes)?
    let p = tree_sitter.parser_new()
    let _ = tree_sitter.parser_set_scanner(mut p, lang)

    let tree = tree_sitter.parse_fresh(mut p, lang, old_src)
    let old_root = tree_sitter.tree_root(tree) ?? return std.bytes.Bytes.new()

    let edit = tree_sitter.InputEdit {
        start_byte: 4,
        old_end_byte: 5,
        new_end_byte: 7,
        start_point: tree_sitter.point_for_offset(old_src, 4),
        old_end_point: tree_sitter.point_for_offset(old_src, 5),
        new_end_point: tree_sitter.point_for_offset(new_src, 7),
    }
    let edited = tree_sitter.parser_edit_tree(mut p, mut tree, old_root, edit)
    // Persistent COW reparse keeps `old_root` intact in `tree`; use `parse_incremental`
    // instead when you no longer need prior snapshots and want suffix compaction.
    let new_root = tree_sitter.parse_incremental_from(mut p, mut tree, lang, new_src, edited)

    let out = std.bytes.Bytes.with_capacity(256)
    tree_sitter.write_sexp_root(tree, new_root, lang, mut out)
    out
}
```

## Supported vs Missing

| Area | Status | Notes |
|---|---|---|
| Full GLR split and merge | Supported | Flat deterministic stack (`det_stack`) promotes lazily to an arena-indexed GSS on shift/reduce or reduce/reduce conflicts and demotes once versions merge. |
| Dynamic precedence | Supported | Signed `i16` per-action `dynamic_precedence` with sparse parallel storage when a grammar uses it. |
| Tree-sitter ABI 14 & 15 tables | Supported | Compact `.bstb` v2 binary loader (`load_language`) with dense expansion under `DENSE_TABLE_LIMIT` and `small_parse_table` fallback. |
| Load-time & parse-time hardening | Supported | `MAX_LARGE_TABLE_CELLS` (16M) cap, incremental RLE decode with expansion-bound check, empty non-EOF start rejection, `O(n)` prefix-sum Unicode range and `small_parse_table` validation, and zero-width step progress guards (`MAX_ZERO_WIDTH_STEPS = 4096`). |
| Keyword lexing & reserved words | Supported | `keyword_capture_token` extraction, `keyword_lex` DFA, and ABI 15 `reserved_word_set_id` filtering. |
| `Point` (`TSPoint`) tracking | Supported | 32-byte `Node` with inline sparse `PointExtent` (zero overhead for single-line nodes), `point_add`/`point_sub`/`point_sat_sub`/`point_for_offset`, and `write_points_root`. |
| Persistent COW edits & reuse | Supported | `parser_edit_tree` clones only the edited spine; `parse_incremental_from` preserves prior roots, while `parse_incremental` compacts live suffixes. Day-Stout-Warren balancing keeps repetition spines balanced. |
| External scanner interface | Supported | `ExtScanner` dispatch with per-node serialized state across GLR forks, reuse, and compaction. |
| Upstream grammar parity | Supported | Verified byte-identical S-expressions against `libtree-sitter` on JSON (ABI 14), regex (ABI 15), C (ABI 15), and JavaScript (ABI 15). |
| `TSQuery` engine | Supported | Iterative `.scm` query compiler (`query_new` / `query_new_bytes` keyed via `std.sys.Random`, plus pure deterministic `query_new_with_key` / `query_new_bytes_with_key` taking a `std.crypto.SipKey`) and lazy `QueryCursor` matcher (`query_cursor_next_match` / `query_cursor_next_capture`) with explicit depth/table/match limits, byte/point/containing ranges, `query_disable_pattern` / `query_disable_capture`, and zero-dep predicate evaluation (`query_eval_predicates`, with caller-supplied `TextMatcher` and `PropertyProvider` hooks for regex and property predicates). |
| Minimum-cost error recovery | Missing | Uses deterministic panic-mode fallback rather than full minimum-cost repair. |
| Non-contiguous included ranges | Missing | Parses a single contiguous byte slice (`[u8]`). |
| UTF-16 input | Missing | Expects UTF-8 byte slices. |
| Bundled external scanners beyond JS | Missing | Only the pure-Blood JavaScript scanner is bundled; other grammars requiring external scanners return `false` from `parser_set_scanner`. |
| Runtime grammar compilation | Missing | Grammars must be pre-extracted into `.bstb` v2 tables ahead of time. |

## Choosing between `pkg/tree_sitter` and `pkg/syntax`

Use `pkg/tree_sitter` when you need a concrete syntax tree, named/field-indexed nodes, incremental reparsing after edits, code folding, or structural navigation. Use `pkg/syntax` when you only need fast, single-pass, line-oriented token tones for display.
