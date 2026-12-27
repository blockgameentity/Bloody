# yaml

Pure-Blood, zero-`unsafe` YAML 1.2.2 parser and emitter (`namespace yaml`, no capabilities required,
no FFI).

## Design
- **Flat 16-byte preorder tape** (`Doc`) with a sparse side table for anchors and tags, so common
  untagged scalars carry no heap allocation or per-node property pointer.
- **Borrowed-source zero-copy parsing** (`Doc.parse_view_into*`, `Doc.parse_bytes_view_into`,
  `Doc.parse_all_view_into*`) reusing caller-owned `ParseScratch` and `Doc` buffers, plus owned
  `parse*` / `Doc.parse*` entry points that retain a copy of the source. View-parsed `Doc` values
  track `has_src` / `src_len` and bounds-check every span slice, so calling non-`_with` accessors
  (`get`, `as_bytes`, `as_str`, `emit`, `Doc.to_events`, etc.) without a retained source or passing
  a truncated/mismatched `src` to `*_with` accessors returns `.None` or empty rather than trapping.
- **SIMD-accelerated scanning** (`std.simd.u8x32`) with full RFC 3629 UTF-8 and YAML 1.2.2
  `c-printable` validation on every parse (allowing `nb-json` characters inside quoted scalars).
- **Lazy YAML 1.2.2 Core Schema resolution** (`is_null*`, `as_bool*`, `as_i64*`, `as_u64*`,
  `as_f64*`) and bounded alias resolution (`resolve`, `resolve_with_budget`) backed by a reusable
  per-document open-addressing anchor index.
- **Configurable safety limits** (`Options`: `max_depth`, `max_nodes`, `max_alias_expansions`,
  `max_decoded_bytes`, `max_input_bytes`, `allow_duplicate_keys`, `validate_aliases`, `hash_seed`).
  `max_input_bytes` is hard-capped at `MAX_SAFE_INPUT` (`0x3FFF_FFFF`, 1 GiB - 1), `max_nodes` and
  `max_decoded_bytes` are clamped to `0x7FFF_FFFF` (2 GiB - 1, initial node pre-reservation capped
  at 1,048,576 nodes), and each document allows at most `MAX_TAG_HANDLES` (`256`) `%TAG` directives.

## Conformance & Compatibility
- Targets the official `yaml-test-suite` (`data-2022-01-17`) with exact `test.event` output via
  `Doc.to_events`. The full-suite runner and its case-level results, including how error cases
  are scored, are not checked in, so no pass count is claimed here; `yaml_tests.blood` covers
  `test.event` formatting and error cases.
- Default `Options.default()` enables `allow_duplicate_keys: true` and `validate_aliases: false`
  (matching `yaml-test-suite`, `libyaml`, and `rapidyaml`); set `allow_duplicate_keys: false` or
  `validate_aliases: true` for strict key/alias rejection.
- `allow_duplicate_keys: false` compares keys by resolved tag and canonical value (YAML 1.2.2,
  3.2.1.3): `1` and `0x1`, `~` and `null`, or an alias and its target are the same key, while `1`,
  `1.0` and `"1"` are three. Collection keys compare by content, and mapping entries in any order.
  Floats compare as `f64`. An integer longer than 1024 decimal digits is compared only with other
  decimals. An alias inside the collection it names compares by which collection that is.
- `get` matches the text of a key, following an alias key to its target, so `get(map, "1")` does not
  find `0x1`.

## API
- **Types:** `Doc`, `ParseScratch`, `NodeId`, `NodeKind`, `ScalarStyle`, `Options`, `EmitOptions`,
  `Error`, `ErrorKind`
- **Parse:** `parse`, `parse_bytes`, `parse_with`, `parse_bytes_with`, `parse_all`,
  `parse_all_bytes`, `parse_all_with`, `parse_all_bytes_with`, `Doc.parse*`, `Doc.parse*_into*`,
  `Doc.parse*_view_into*`
- **Inspect:** `root_id`, `doc_root`, `doc_count`, `kind`, `scalar_style`, `is_flow`,
  `child_count`, `pair_count`, `first_child`, `next_sibling`, `next_child`, `subtree_end`, `at`,
  `get`, `get_with`, `as_bytes*`, `as_str*`, `anchor*`, `tag*`, `alias_name*`, `resolve*`,
  `is_null*`, `as_bool*`, `as_i64*`, `as_u64*`, `as_f64*`
- **Emit:** `emit`, `emit_with`, `emit_with_src`, `Doc.to_events`, `Doc.to_events_with`
