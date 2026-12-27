# Blood's BIR verifier and prover

> Status: normative — invariants and rationale only; inspect live definitions with `blood map compiler/prove --sig --deps` and `blood show`.

`compiler/prove` is a certificate-checking verifier, not a proof assistant. Entry points in
`compiler/prove/verify_bir.blood` (with helpers under `compiler/prove/bir/`) share one `BirCfg` across structural/SSA/type checks, numeric
abstract interpretation (`compiler/prove/kernel.blood`, `compiler/prove/domain.blood`),
and ownership checks (`compiler/prove/verify_bir_own.blood`), discharging provable bounds, overflow,
negation, division, and shift guards. Planning (`compiler/link/plan_unit.blood`) runs
`infer_and_verify_unit` (`Mode.Infer`); direct emission (`compiler/emit/direct/bucket.blood`) requires
a `VerifiedUnit` token minted solely by `verify_direct_unit` after checking the body and attached
leaves in `Mode.Check`; non-emitting callers (`compiler/link/link.blood`) scan `types`, `structs`, and
`enums` (checking `def`/enum-group indices against `refs.len()`, without inspecting `refs` rows) once
via `VerifiedModule.new` (immutably borrowing `BirModule` beside its private `OwnMemo`).
`compiler/prove/witness_tests.blood` holds a test-only, pure-Blood, zero-search replay oracle.

## Invariants and trust boundaries

- **Fail-closed gate.** Module tables validate before bodies, and structural checks precede domain and
  ownership checks (e.g. `BirOp.LendPlace` requires a matching `BirTypeNode.View` destination, rejecting
  `Mut` with `VerifyRule.LoadType`). Unproved `Proved`/`IndexMax`/`NoWrap`/`NonZero`/`InRange` claims
  fail `ProofInvalid` in `Mode.Check`, and on feasible subtrees in `Mode.Infer` when already claimed
  (`Mode.Infer` skips infeasible subtrees that `Mode.Check` still walks to reject forged claims).
  `compiler/emit/dev/projection.blood` skips `verify_direct_unit` only for `.ClosureChecked` units with
  no leaves or services, still calling `verify_module_types`.
- **Zero-search witness replay.** The test-only oracle in `compiler/prove/witness_tests.blood`
  (`replay_diff_witness_scoped`, `replay_neg_cycle_i64`) performs no search,
  recursion, allocation, or calls into `compiler/prove/kernel.blood` or
  `compiler/prove/kernel/sssp.blood`. It serves as a standalone test and property oracle and is
  not called on the production solver path. Empty path witnesses pass iff
  `active_len <= edges.len() && src == dst && 0 <= bound` (bypassing `node_limit`, as `v - v = 0`),
  and empty negative-cycle witnesses always fail.
- **`CAP_LIMIT` ceiling (`< 2^48`).** `CAP_LIMIT` (`compiler/codegen/layout.blood`, matching
  `std.rt.BUF_CAP_LIMIT` in `std/rt/buf.blood`) is the `1 << 48` capacity-word niche start for 64-bit
  `buf<T>` (`str` uses `STR_NICHE_FIRST`; `PtrWidth.B32` disables capacity niches), and `vb_len_of`
  mints `str`, `[T]`, and `buf<T>` lengths as `[0, CAP_LIMIT - 1]`. Raw-part constructors and foreign
  slice ingress enforce this across LLVM 64-bit, Wasm 32-bit (`PtrWidth.B32`, adding tighter 32-bit
  pointer, non-ZST byte-span, and non-SSO `str` bounds), native dev, and the BIR VM
  (`compiler/eval/value/rt.blood` caps `RtBufFromParts`; `compiler/eval/interp.blood` rejects raw
  slice/string builders). Writable `Bytes`/`Vec` pointers passed to `extern` C callees are trusted to
  keep `len <= cap < CAP_LIMIT` (or `cap == 0` with `len < CAP_LIMIT` for non-empty static buffers);
  production `CCall` epilogues do not recheck buffer capacities.
- **No `assume` or bypass flags.** BIR has no `assume` op and no `--unproved`/`--no-prove` flag;
  unproved `Mode.Infer` guards stay `Bounds.Checked` (`compiler/bir/types.blood`) or checked ops.
- **No SMT in the prover or its CI.** `compiler/prove` stays pure Blood, deterministic, and fast.
  External SMT solvers (Z3, Bitwuzla) belong strictly offline as a differential soundness oracle for
  transfer functions; revisit only if a measured corpus gap resists deterministic domains in budget.
- **Wrapping ops and `uspan_cmp_bound`.** `Mode.Infer` upgrades `IntAddWrap`, `IntSubWrap`,
  `IntMulWrap`, and `IntNegWrap` to `NoWrap` only when proved safe. `ShlWrap` and `ShrWrap` remain
  wrapping ops even when proved in `0..bits`; only their abstract transfer uses `ShlInRange` /
  `ShrInRange` semantics (masking by `bits - 1` agrees only there). Unproved binary wrapping ops stay
  wrapping and yield a fresh register. `uspan_cmp_bound` returns `None` when empty,
  when `other` is inverted, or on `CmpOp.Ne`: both callers handle `Ne` before calling it.
  `cfg_range_compare_now` in `compiler/check/cfg_passes/range.blood` handles `CmpOp.Ne` for a
  singleton `other` (emitting `range_empty_span()` when `whole == [k, k]`, trimming a matching
  endpoint when `whole.lo < whole.hi`, and leaving other spans unchanged) and maps `None` to
  `range_empty_span()` only for the remaining comparisons. `law_compare` in
  `compiler/check/sig/law.blood` trims a matching `domain` endpoint for `BinOp.Ne` when
  `domain.hi > domain.lo` and otherwise returns `None`, which `law_clauses_into` records as
  `SigLawClause.Unread` (along with `None` from `uspan_cmp_bound`).

## Code the prover can follow

- Pass `(bytes, at, end)` with `at <= end` and `end <= bytes.len()`, not a remaining length that needs
  `rem <= len - at`. If the base isn't zero, slice once at the start.
- Write `at <= len` before any `len - at`. The clauses of a `requires` run in order and `&&` stops early,
  so the subtraction can't underflow.
- Bound a loop by what's left: `while len - at >= K`, with `at <= len` already known. Or check the
  precondition and return before branches join.
