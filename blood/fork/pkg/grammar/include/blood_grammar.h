/* blood_grammar C11 ABI header.
 *
 * Declarations match `blood build --cdylib --emit-header blood_grammar`.
 *
 * Ownership & lifetime:
 *   - All non-zero handles are opaque, generation-checked 64-bit tokens; 0 denotes failure.
 *   - `bg_vocab_free` marks a vocabulary closed to new public queries/compilations immediately and
 *     defers final storage release until every compiled grammar and matcher referencing it is freed.
 *     Calling `bg_vocab_free`, `bg_grammar_free`, or `bg_matcher_free` more than once is a no-op.
 *   - `bg_grammar_free` may be called while matchers created from it remain alive; each matcher
 *     owns its compiled grammar copy and retains the underlying vocabulary and shared L2 cache.
 *   - Invalid, zero, or fully released handles fail immediately with `BG_ERR_HANDLE` (or `0`).
 *
 * Concurrency & embedding:
 *   - Distinct matchers sharing a vocabulary or grammar may be used concurrently from multiple
 *     threads. Calling threads (including a C host's main thread) should call
 *     `blood_thread_enter()` before invoking `bg_*` and `blood_thread_leave()` before exit so
 *     thread-local allocator caches flush cleanly.
 *   - A single matcher handle is exclusively operated; concurrent calls on the same matcher spin
 *     briefly with bounded backoff (no OS sleep) and return `BG_ERR_HANDLE` if it remains busy.
 *   - Mutable output slices must not alias each other or any input slice.
 *
 * Preflight & batch semantics:
 *   - `bg_matcher_step` and `bg_matcher_speculative_step` validate output buffer lengths before
 *     accepting `accepted_token`. On `BG_ERR_LIMIT`, caller output buffers are left untouched in
 *     `bg_matcher_fill_bitmask`, `bg_matcher_step`, `bg_matcher_verify_draft`,
 *     `bg_matcher_speculative_step` (which also leaves `accepted_token` uncommitted), and the failing
 *     row of `bg_accept_and_fill_batch*`.
 *   - `bg_matcher_verify_draft` accepts the longest valid prefix of `draft_tokens` under a single
 *     matcher lock and vocabulary stripe checkout, optionally fills `out_bitmask` at the stop or
 *     rejection state, and writes the accepted prefix length into `out_accepted_count[0]`.
 *     Both `(NULL, 0)` and `(non_null, 0)` for `out_bitmask` skip the post-accept fill and return
 *     `BG_OK`; a non-empty `out_bitmask` with `out_bitmask_len < n_words` (or `n_words == 0`)
 *     returns `BG_ERR_ARGS`. Passing `(NULL, 0)` (or any `len == 0`) for `out_accepted_count`
 *     returns `BG_ERR_ARGS`, and `out_accepted_count_len < 1` is validated before `matcher_h`
 *     handle lookup. Per the library-wide `--cdylib` slice ABI, passing `(NULL, len > 0)` for any
 *     of the three slice arguments (`draft_tokens`, `out_bitmask`, `out_accepted_count`) triggers
 *     an ABI trap returning `0` with `blood_cdylib_last_trap() == 1` (not `BG_ERR_ARGS`).
 *     `BG_NO_TOKEN` (`-1`) or out-of-range (`>= n_tokens`) draft tokens terminate the accepted
 *     prefix with `BG_OK` (neither skipped nor returning `BG_ERR_ARGS`). Committed steps (up to
 *     the most recent `BG_HIST_CAP`) are published to the rollback ring only after the full call
 *     succeeds; on `BG_ERR_LIMIT`, state, ring, `out_bitmask`, and `out_accepted_count` stay intact.
 *   - `bg_accept_and_fill_batch*` validates all handles, homogeneous vocabulary membership
 *     (`BG_ERR_VOCAB_MISMATCH`), duplicate handles or scatter indices (`BG_ERR_ARGS`),
 *     stride >= mask words, output buffer bounds, non-negative in-range scatter indices, and any
 *     non-empty `out_accepted` length before advancing any matcher.
 *   - `bg_accept_and_fill_batch` stops at the first rejected token and returns `BG_ERR_REJECTED`
 *     (earlier rows remain advanced; do not blindly retry the whole batch).
 *     `bg_accept_and_fill_batch_flags` and `bg_accept_and_fill_batch_indexed` process every row
 *     and write `1` (accepted or no token supplied) or `0` (rejected) into `out_accepted` when
 *     `out_accepted_len >= matcher_handles_len` (pass `NULL, 0` to omit flags).
 *   - `BG_NO_TOKEN` (`-1`) skips token acceptance in `bg_matcher_step`, `bg_matcher_speculative_step`,
 *     and batch token arrays, or disables `bound_token_id` in `bg_matcher_set_trigger*` (in
 *     `bg_matcher_verify_draft`, it terminates the accepted prefix instead).
 *   - `BG_ERR_COMPILE_TIMEOUT` (`-8`) is a reserved status code for caller-enforced deadlines;
 *     the library does not run an internal compile timer.
 */
#ifndef BLOOD_GRAMMAR_H
#define BLOOD_GRAMMAR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI version */
#define BG_ABI_VERSION 1u

/* Status codes (int32_t; 0 = success, negative = error) */
#define BG_OK 0
#define BG_ERR_HANDLE (-1)
#define BG_ERR_VOCAB_MISMATCH (-2)
#define BG_ERR_ARGS (-3)
#define BG_ERR_INVALID (-4)
#define BG_ERR_LIMIT (-5)
#define BG_ERR_UNSUPPORTED (-6)
#define BG_ERR_REJECTED (-7)
#define BG_ERR_COMPILE_TIMEOUT (-8)
#define BG_ERR_INTERNAL (-9)

/* Dialects (uint32_t; pass -1 as dialect_override to inherit vocabulary dialect) */
#define BG_DIALECT_XGRAMMAR 0u
#define BG_DIALECT_LLGUIDANCE 1u
#define BG_DIALECT_RFC8259 2u

/* Compile and vocabulary flags (uint32_t) */
#define BG_FLAG_ANY_WHITESPACE 1u
#define BG_FLAG_STRICT_MODE 2u
#define BG_FLAG_HAS_STRICT_OVERRIDE 4u
#define BG_FLAG_ANY_ORDER 8u
#define BG_FLAG_ZERO_TAIL_PAD 16u

/* Fixed API limits and sentinels */
#define BG_HIST_CAP 256u
#define BG_MAX_TRIGGER_TOKENS 253u
#define BG_NO_TOKEN (-1)

extern uint32_t bg_abi_version(void);
extern int32_t bg_accept_and_fill_batch(const uint64_t *matcher_handles_ptr, size_t matcher_handles_len, const int32_t *accepted_tokens_ptr, size_t accepted_tokens_len, uint32_t *out_bitmasks_ptr, size_t out_bitmasks_len, uint32_t row_stride_words);
extern int32_t bg_accept_and_fill_batch_flags(const uint64_t *matcher_handles_ptr, size_t matcher_handles_len, const int32_t *accepted_tokens_ptr, size_t accepted_tokens_len, uint32_t *out_bitmasks_ptr, size_t out_bitmasks_len, uint32_t row_stride_words, uint8_t *out_accepted_ptr, size_t out_accepted_len);
extern int32_t bg_accept_and_fill_batch_indexed(const uint64_t *matcher_handles_ptr, size_t matcher_handles_len, const int32_t *accepted_tokens_ptr, size_t accepted_tokens_len, const int32_t *row_indices_ptr, size_t row_indices_len, uint32_t *out_bitmasks_ptr, size_t out_bitmasks_len, uint32_t row_stride_words, uint8_t *out_accepted_ptr, size_t out_accepted_len);
extern int32_t bg_batch_fill_bitmask(const uint64_t *matcher_handles_ptr, size_t matcher_handles_len, uint32_t *out_bitmasks_ptr, size_t out_bitmasks_len, uint32_t row_stride_words);
extern uint64_t bg_compile_ebnf(uint64_t vocab_h, const uint8_t *ebnf_utf8_ptr, size_t ebnf_utf8_len, const uint8_t *root_rule_utf8_ptr, size_t root_rule_utf8_len);
extern uint64_t bg_compile_ebnf_ex(uint64_t vocab_h, const uint8_t *ebnf_utf8_ptr, size_t ebnf_utf8_len, const uint8_t *root_rule_utf8_ptr, size_t root_rule_utf8_len, int32_t *out_err_ptr, size_t out_err_len);
extern uint64_t bg_compile_json_schema(uint64_t vocab_h, const uint8_t *schema_json_ptr, size_t schema_json_len, uint32_t flags);
extern uint64_t bg_compile_json_schema_ex(uint64_t vocab_h, const uint8_t *schema_json_ptr, size_t schema_json_len, uint32_t flags, int32_t dialect_override, int32_t *out_err_ptr, size_t out_err_len);
extern uint64_t bg_compile_regex(uint64_t vocab_h, const uint8_t *pattern_utf8_ptr, size_t pattern_utf8_len, uint32_t flags, int32_t *out_err_ptr, size_t out_err_len);
extern uint64_t bg_compile_structural_tag(uint64_t vocab_h, const uint8_t *tag_json_ptr, size_t tag_json_len, uint32_t flags);
extern void bg_grammar_free(uint64_t grammar_h);
extern uint32_t bg_grammar_has_forks(uint64_t grammar_h);
extern uint32_t bg_grammar_inst_count(uint64_t grammar_h);
extern int32_t bg_matcher_accept_bytes(uint64_t matcher_h, const uint8_t *raw_bytes_ptr, size_t raw_bytes_len);
extern int32_t bg_matcher_accept_token(uint64_t matcher_h, int32_t token_id);
extern uint64_t bg_matcher_clone_reset(uint64_t matcher_h);
extern int32_t bg_matcher_speculative_step(uint64_t matcher_h, int32_t accepted_token, const int32_t *draft_tokens_ptr, size_t draft_tokens_len, uint32_t *out_bitmasks_ptr, size_t out_bitmasks_len, int32_t *out_validated_drafts_ptr, size_t out_validated_drafts_len);
extern int32_t bg_matcher_fill_bitmask(uint64_t matcher_h, uint32_t *out_bitmask_ptr, size_t out_bitmask_len);
extern int32_t bg_matcher_find_jump_forward(uint64_t matcher_h, uint8_t *out_buf_ptr, size_t out_buf_len);
extern void bg_matcher_free(uint64_t matcher_h);
extern int32_t bg_matcher_is_complete(uint64_t matcher_h);
extern int32_t bg_matcher_is_terminated(uint64_t matcher_h);
extern uint64_t bg_matcher_new(uint64_t grammar_h);
extern uint64_t bg_matcher_new_ex(uint64_t grammar_h, const uint32_t *override_stops_ptr, size_t override_stops_len, uint32_t has_override, uint32_t terminate_without_stop);
extern int32_t bg_matcher_probe_token(uint64_t matcher_h, int32_t token_id);
extern int32_t bg_matcher_reset(uint64_t matcher_h);
extern int32_t bg_matcher_rollback(uint64_t matcher_h, uint32_t num_tokens);
extern int32_t bg_matcher_set_trigger(uint64_t matcher_h, int32_t trigger_token, int32_t bound_token_id);
extern int32_t bg_matcher_set_trigger_tokens(uint64_t matcher_h, const int32_t *trigger_ids_ptr, size_t trigger_ids_len, int32_t bound_token_id);
extern int32_t bg_matcher_step(uint64_t matcher_h, int32_t accepted_token, uint32_t *out_bitmask_ptr, size_t out_bitmask_len);
extern int32_t bg_matcher_verify_draft(uint64_t matcher_h, const int32_t *draft_tokens_ptr, size_t draft_tokens_len, uint32_t *out_bitmask_ptr, size_t out_bitmask_len, int32_t *out_accepted_count_ptr, size_t out_accepted_count_len);
extern int32_t bg_shadow_compare_step(const uint32_t *bg_mask_ptr, size_t bg_mask_len, const uint32_t *ref_mask_ptr, size_t ref_mask_len, uint32_t vocab_size, int32_t *out_first_diff_token_ptr, size_t out_first_diff_token_len);
extern void bg_vocab_free(uint64_t vocab_h);
extern int32_t bg_vocab_last_error(uint64_t vocab_h);
extern uint32_t bg_vocab_logits_size(uint64_t vocab_h);
extern uint32_t bg_vocab_mask_words(uint64_t vocab_h);
extern uint64_t bg_vocab_new(const uint32_t *offsets_ptr, size_t offsets_len, const uint8_t *data_ptr, size_t data_len, const uint32_t *stop_ids_ptr, size_t stop_ids_len, uint32_t dialect);
extern uint64_t bg_vocab_new_ex(const uint32_t *offsets_ptr, size_t offsets_len, const uint8_t *data_ptr, size_t data_len, const uint32_t *stop_ids_ptr, size_t stop_ids_len, const uint32_t *special_ids_ptr, size_t special_ids_len, uint32_t logits_vocab_size, uint32_t flags, uint32_t dialect);
extern uint32_t bg_vocab_size(uint64_t vocab_h);

/* Embedding runtime hooks for foreign threads and trap diagnostics. */
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
extern const char *blood_last_trap_msg(void);
extern int32_t blood_cdylib_last_trap(void);

#ifdef __cplusplus
}
#endif

#endif /* BLOOD_GRAMMAR_H */
