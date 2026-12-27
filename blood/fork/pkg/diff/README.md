# diff

`pkg/diff` compares bytes, writes unified patches, applies one file's patch, and matches edits in
pure Blood with `caps: []`. `apps/bdiff` handles files, directories, and terminal output.

```blood
let old = "port = 8000\n"
let new = "port = 8080\n"
let patch = diff.format_unified(old, new, "before", "after", 3)
let rebuilt = diff.apply_unified(old, patch)?
assert rebuilt.view_of().eq(new)
```

## Public API

| Call | Result |
| --- | --- |
| `diff_lines(a, b)` | Maximal `Equal`, `Delete`, and `Insert` runs. |
| `stats(edits)`, `group_hunks(edits, context)` | Counts; owned hunks with ranges. |
| `format_unified` / `format_unified_raw` | Unified patch from UTF-8 or byte labels; zero bytes when identical. |
| `apply_unified(base, patch)` | Exact-context single-file applier; fails with `PatchError`. |
| `patch_rows(patch)` | Zero-copy cursor over unified patches. |
| `compare(a, b, options, context)` | `Comparison` with script; stream `Section`s via `next`, plus `changed`, `visible_stats`. |
| `same_lines(a, b, options)` | Case/space-folding comparison without a script. |
| `Differ.new(move base)` | Reusable base and scratch: `update`, `edits`, `original`. |
| `jsdiff_runs`, `jsdiff_patch` | `diff@8.0.4`-compatible runs and patch formatting. |
| `edit_matches`, `edit_apply` | Exact LF, Unicode, and trailing-whitespace matching; preserves region line endings. |

`Options` selects `space` (`.Exact`, `.Trailing`, `.Change`, `.All`), `ignore_case` (ASCII-only),
`ignore_blank`, and `algorithm` (`.Standard`, `.Minimal`). Zero-based offsets; `Edit` has
`op`, `a_start`, `a_len`, `b_start`, `b_len`, covering both inputs in order.

## Limits

`apply_unified` checks context and deleted lines byte for byte and never writes partial output.
`PatchError` is `NotAPatch` (no line field), or `BadHunk`, `Mismatch`, or `MultiFile` (a second
`--- ` or `diff --git ` header) with 0-based patch line `at`. Formatting then applying round trips
exactly for differing inputs, including CRLF and missing newlines; identical inputs emit zero bytes,
which `apply_unified` rejects with `NotAPatch` (skip applying empty patches). Ignore flags describe only visible changes; use
exact comparison for round trips and `Comparison.changed(a, b)` to settle `ignore_blank`.

Standard bounds search work and may tie differently from `diff_lines`; `.Minimal` searches
shortest and can take quadratic time. Large ranges fall back to replacement. `patch_rows` `raw`
spans include trailing newlines and partition the patch; `label`, `section`, and `text` omit
markers and newlines.

## C ABI

```sh
blood build pkg/diff --cdylib --target wasm32-unknown-unknown -o libblood_diff.wasm
blood build pkg/diff --cdylib -o libblood_diff.so --emit-header blood_diff.h
```

Ten exports: `blood_diff_abi_version`, `blood_diff_unified`, `blood_diff_patch`,
`blood_diff_lines`, `blood_edit_find`, `blood_edit_replace`, `blood_differ_new`,
`blood_differ_lines`, `blood_differ_unified`, `blood_differ_free`.
`blood_diff_abi_version()` returns `1`. `blood_diff_unified` writes jsdiff-compatible unified patches
(one-shot header flags are separate from `blood_differ_unified`); `blood_diff_patch` prepends a
little-endian 16-byte counts header; `blood_diff_lines` prepends a little-endian 16-byte header
before 40-byte runs;
`blood_edit_find` returns spans and matched tier; `blood_edit_replace` returns the replaced file.

Writers return the total byte length needed and write `min(total, cap)`; pass `cap == 0` to size.
Lengths exceeding `INT64_MAX` (`std.i64.MAX`), packed-total overflow, or overflowing 32-bit header fields return
`-1` (`BDIFF_ERR_OVERFLOW`). Malformed UTF-8 is compared as opaque bytes.

- **Slices:** `(NULL, 0)` is the only legal null (sizing probe). `(NULL, n)` for `n > 0` or an
  impossible length is rejected before entering Blood: the native trap firewall returns `0`
  (which collides with a valid 0-byte writer length), while freestanding `wasm32` traps. Nonempty
  slices must be live and output must be disjoint from inputs.
- **JS/Bun callers:** Use `BigInt` for handles and writer results in Wasm and `bun:ffi`. JavaScript
  strings are UTF-16; `Buffer.from(text, "utf8")` replaces unpaired surrogates (`0xD800..0xDFFF`)
  with 3-byte `U+FFFD`, shifting returned byte offsets and spans. Reject or pass through unpaired
  surrogates before encoding and convert returned byte offsets back to UTF-16 indices (for example, `bytes.subarray(0, offset).toString("utf8").length` for valid UTF-8 on a character boundary).

`blood_differ_new(base, len)` copies the base once and returns an opaque `uint64_t` handle (0 on
failure); the base can be released immediately. Updates, labels, and output are borrowed for the
call; reuse retains indexes, scratch, and buffers. Serialize calls. `blood_differ_lines` and
`blood_differ_unified` take `flags = 0` or `BDIFF_MINIMAL` (1); bad flags or an invalid, stale,
or busy handle return `-2` (`BDIFF_ERR_INVALID`) without writing. `blood_differ_free` ignores
zero, invalid, busy, and freed handles; busy handles still need freeing.
