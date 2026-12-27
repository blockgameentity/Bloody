# grammar

Pure-Blood constrained-decoding engine with a C11 shared-library ABI (`bg_*`) supporting JSON Schema, regular expressions, EBNF grammars, and structural tags.

## Layout

- `package.blood`, `*.blood` — `grammar` package source at the package root
- `include/blood_grammar.h` — C11 header (status/dialect/flag constants, lifetime contract, `bg_*` exports)
- `build.sh` — builds `libblood_grammar.{so,dylib}`
- `test_capi.c` — standalone C11 ABI and concurrency test

## Build and test

```sh
./pkg/grammar/build.sh -o target/libblood_grammar.so
cc -std=c11 -Wall -Wextra -Werror -O2 -Ipkg/grammar/include pkg/grammar/test_capi.c \
  target/libblood_grammar.so -Wl,-rpath,'$ORIGIN' -lpthread -o target/test_capi
./target/test_capi
```

Blood unit tests:

```sh
blood test pkg/grammar/
```

## Dialect and grammar contract

- **Dialects:** `BG_DIALECT_XGRAMMAR` (0), `BG_DIALECT_LLGUIDANCE` (1), and `BG_DIALECT_RFC8259` (2). Prefer matching the grammar dialect to the vocabulary dialect; cross-dialect `dialect_override` skips vocabulary-specific string slabs and falls back to exact VM stepping.
- **Strict JSON objects:** bare `{"type":"object"}` stays open. An object with constraint keywords (`properties`, `patternProperties`, `required`, `minProperties`/`maxProperties`, `dependencies`) and no explicit `additionalProperties` rejects unknown keys when `BG_FLAG_STRICT_MODE` is set.
- **`prefixItems`:** in `BG_DIALECT_XGRAMMAR` with `BG_FLAG_STRICT_MODE` and no explicit `minItems`, all tuple items are required (rejecting `[]`). Under `BG_DIALECT_RFC8259` or with explicit `minItems: 0`, `[]` is allowed.
- **Root `{}`:** in `BG_DIALECT_XGRAMMAR`, an unconstrained root `{}` rejects leading whitespace; nested object values and array elements keep normal whitespace when `BG_FLAG_ANY_WHITESPACE` is set.
- **Structural whitespace:** `[ \n\t]` in `BG_DIALECT_XGRAMMAR`; `[ \n\t\r]` in `BG_DIALECT_RFC8259`.
- **String content and `minLength: 0`:** `minLength: 0` with no `maxLength` uses the unbounded string mode (preserving JSON escapes and tabs). In JSON `pattern` (such as `^[^"]{1,5}$`), `grammar` enforces JSON wire framing rather than accepting raw unescaped control bytes or invalid UTF-8 lead bytes.
- **Numeric `multipleOf`:** enforced by an exact DFA (for example, `multipleOf: 2` rejects EOF after `1`, unlike looser JSON Schema matchers).
- **Unicode scalar ranges:** character classes in JSON `pattern`, `bg_compile_regex`, and EBNF decode Unicode scalar endpoints (including BMP/CJK and 4-byte supplementary planes, and negated ranges) into UTF-8 byte transitions. Unsupported constructs (`\p`/`\P`, POSIX bracket classes `[:...:]`/`[....]`/`[=...=]`, shorthand range endpoints like `[\d-a]`, unpaired surrogates, reversed ranges, and unrecognized letter escapes) fail closed.
- **Structural tags:** `any_text` combines its `excludes` list (including `excludes: []`) with the enclosing `end` terminator.
- **Completion vs. termination:** `bg_matcher_is_complete` reports whether EOF closure is reachable (including nullable branches); `bg_matcher_is_terminated` reports whether sampling has stopped (after accepting a stop token, or upon reaching a complete state when created with `terminate_without_stop`).
- **Override stop tokens:** `bg_matcher_new_ex` with `has_override != 0` replaces the vocabulary's default stop set and reevaluates non-special default stop tokens removed from the override across all fast paths and `bg_matcher_speculative_step`.
- **Triggers:** `bg_matcher_set_trigger` and `bg_matcher_set_trigger_tokens` validate every trigger ID and `bound_token_id` against `bg_vocab_size` before mutating the matcher. `bg_matcher_accept_bytes` returns `BG_ERR_ARGS` while the matcher is in the bound-forced trigger state.
- **Rollback and speculation:** each matcher keeps a circular rollback ring of `BG_HIST_CAP` (256) committed steps. `bg_matcher_verify_draft` verifies and commits the longest valid prefix of a draft token array (and optionally fills the next-token bitmask) in a single lock/stripe acquisition, rolling back cleanly on `BG_ERR_LIMIT`. `bg_matcher_speculative_step` evaluates drafts without pushing onto the committed rollback ring.
- **Safety limits:** exceeding stack depth (1024), active fork states (4096), epsilon work (16384), stack frames (131072), or DFS stack entries (262144) returns `BG_ERR_LIMIT` without publishing a partial mask or corrupting matcher state.
- **Lifetime and errors:** see `include/blood_grammar.h` for refcounted handle lifetime, thread registration, and batch preflight rules. `BG_ERR_COMPILE_TIMEOUT` (`-8`) is reserved for caller-side deadlines.
