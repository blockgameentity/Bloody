# `apps/bawk2/INTERFACE.md` — Authoritative Cross-Module Contract

## 1. Grammar Rules (POSIX.1-2024 and Compatibility Cases)

1. Relational chaining (`1 < 2 < 3`, `3 > 2 > 1`): **syntax error** in both default and `--posix` modes.
2. Match chaining (`"a" ~ /a/ ~ /1/`): **allowed** in both modes (`1`).
3. RHS assignment (`a == b = 1`): **allowed** in both modes (`1 1`).
4. `T.expr:122` (`$1~/abc/ !$2`): **pure POSIX.1-2024** (`$1 ~ (($0 ~ /abc/) (!$2))`, `CAT` tighter than relop tighter than `~`/`!~`); no `CAT` exception.
5. Ternary newlines (`a ?\n 10 :\n 20`): **allowed** in default mode, **rejected** under `--posix`.
6. Unescaped `/` inside `[...]` (`/[/]/`): **allowed** in both modes (including POSIX bracket classes `[:...:]`, `[....]`, `[=..=]`).
7. `print "x" | getline`: parses as output-pipe redirect `print "x" | (getline)`.
8. `length(a)` before `a[1] = 42`: returns `0` **without** promoting or committing `a`'s kind.

Binding-power table (lowest to highest): assign `(2,1)` right, ternary `(4,3)` right, `||` `(6,7)` left, `&&` `(8,9)` left, `in` `(10,11)` left, `~`/`!~` `(12,13)` left-chained per rule 2, relops `(14,15)` non-assoc (`>` terminates `ExprCtx.PrintArg`), `cmd | getline` `(16,17)` left (`Full` only), implicit `CAT` `(18,19)` left, `+`/`-` `(20,21)` left, `*`/`/`/`%` `(22,23)` left, unary `!`/`+`/`-` `(_,24)`, `^` `(26,25)` right, post-inc/dec `(29,_)`, pre-inc/dec and `$` `(_,30)`, primary/index/call `(31,_)`.

## 2. Core Runtime & Compiler Invariants

### `Val` & `StrPool` (`value.blood`)
- `Val` is `@repr(C) @derive(Copy, std.Eq)`, **16 bytes, 8-byte aligned**: `{ tag: u8, flags: u8, aux: u16, id: u32, payload: u64 }`.
  - `Int`: `payload` = `i64` bits in `[-2^53, 2^53]`, never `-0.0`.
  - `Float`: `payload` = `f64.to_bits()` (including `-0.0`, `NaN`, infinities, `|x| > 2^53`).
  - `Str`: `id` = `StrId.raw`, `payload` = `0`.
  - `Strnum`: `id` = `StrId.raw`, `payload` = parsed `f64.to_bits()`.
  - `RecSpan`: `id` = field index (`0` = `$0`, `1..=NF` = `$k`), `payload` = `rec_gen`. Ephemeral vreg-only; must be pinned via `pin_slot` in `record.blood` before escaping.
- `StrId` bit 31 (`0x8000_0000`) selects `CompiledProg.str_blob` constants (`STR_EMPTY = 0x8000_0000`). Dynamic IDs are `< 0x7fff_ffff`.
- **Mandatory slot primitives:** Every mutation of `v_regs`, `g_v`, and `mod_fields` uses `copy_slot`, `move_slot`, `replace_slot`, `drop_slot`, or `pin_slot` (in `record.blood`). Never overwrite a live `Val` slot directly.
- **`StrPool.concat_ids` ownership:**
  - Before calling `concat_ids(..., consume_lhs: true)`, the caller **must** extract `let lhs = move_slot(mut dst)` so `dst` holds `Val.uninit()`. Write the returned `StrId` into `dst` without calling `replace_slot`'s release on `dst`.
  - On `RuntimeError`, `concat_ids` releases `lhs_id` iff `consume_lhs && lhs_bytes_opt is .None && lhs_id.is_dyn()`.
  - Fast in-place append runs iff `owns_lhs_dyn && refs[lhs_id] == 1 && !same_dyn`, using `std.mem.replace` to borrow `rhs_buf` without aliasing `bufs[lhs_id]`.
- **Immortal saturation:** `refs[id] == u32.MAX` pins the slot (`immortal_count += 1` once). `assert_str_pool_balanced` (test helper in `spine_tests.blood`) permits `reachable[id] >= 0` for saturated slots when `allow_immortal` is `true`, and requires exact `refs[id] == reachable[id]` otherwise.

### `AwkArray` & `active_iters` (`array.blood`)
- `AwkArray` owns **no** string pool; `str_id_pages` holds `StrId`s owned by `Vm.str_pool`. Every write/delete/clear accepts `mut pool: StrPool` and hashes with `Vm.sip_key` (`SipKey.hash13`).
- While `active_iters > 0`, entry indices are strictly append-only: deletions set `ARR_TAG_DEAD` and **must not** compact or call `clear()`. Reinsertions append at indices `>= limit`. Wholesale `clear()` / `delete arr` / `split(..., arr)` increments `clear_epoch` so open `ForInIter`s terminate cleanly on the next step. Deferred compaction runs once `active_iters` returns to `0`.

### `VarRoot` & `LocalSlot` (`defs.blood`)
- `VarRoot`: `Global { id } | Local { abs } | BuiltinArgv | BuiltinEnviron`.
- `LocalSlot`: `Uninit | Scalar | UnresolvedArg { root } | OwnedArr { id } | AliasArr { root }`.
- Bare-identifier call arguments path-compress to the canonical `VarRoot`. Only the frame owning `OwnedArr { id }` recycles `id` to `Vm.array_pool` on return or unwind.

### `before_record_clobber` & `OutBuf` (`vm/record.blood`, `record.blood`, `streams.blood`)
- `Vm.before_record_clobber(detach_rec0)` runs before every backing-byte or field mutation (field store/inc, `NF` write, `$0` rebuild, `sub`/`gsub` on `$k`/`$0`, any `getline`, buffer refill/compaction, `nextfile`, opening the next input file, and `CallFn` when callee `EffectMask` sets `EFF_MAY_CLOBBER_REC`). `Vm.before_record_clobber(false)` and the in-bounds constant-field `sub`/`gsub` fast path share `field_clobber_ready` (`vm/record.blood`) to skip the barrier (and `vm_set_field`'s eager regex-`FS` split) when `live_rec_spans == 0`, `streams.stdout.pending_len == 0`, and `rec.saved_fs` is not a regex.
  1. Pins every `RecSpan` across active `v_regs` (O(1) skip when `live_rec_spans == 0`).
  2. Calls `streams.stdout.flush_pending_borrow(reader.buf)`.
  3. If `detach_rec0 && !rec.is_owned`, copies `$0` into `rec.owned_rec`.
- `OutBuf` tags pending borrowed slices with `(pending_reader_id, pending_buf_gen, pending_lo, pending_len)`.
- `StreamTable` stores linear `Fd` / `PipeChild` / `InputReader` entries in stable vacant slots (using `free_*` lists + `std.mem.replace`, never `swap_remove`). `close_all(move st)` closes every owner even if an earlier close fails.
- General regex `RS` buffers up to `MAX_REGEX_RS_BYTES` (256 MiB) and fails `RuntimeError` if exceeded; fixed literal multi-char `RS` uses a streaming `L - 1` carry scanner.

### `Instr`, 68-Op `Op`, Wide Operands & `DeoptPoint` (`ir.blood`)
- `Op` has **exact 68** variants (`0..=67`, zero benchmark-named opcodes, no `ArrAddField`, no `NumericLoop`).
- `Instr` is `@repr(C) @derive(Copy, std.Eq)`, **8 bytes, 2-byte aligned**: `{ op: u8, flags: u8, dst: u16, a: u16, b: u16 }`.
- Jumps (`Jmp`, `JmpTrue`, `JmpFalse`) pack a signed `i32` PC target directly in `(a, b)` via `encode_jump_target` / `decode_jump_target`.
- Any other `dst`/`a`/`b` operand exceeding `65534` stores sentinel `WIDE_OPERAND = 0xffff` and appends a sorted `WideEntry { pc, operand_slot, val }` (`0 = dst`, `1 = a`, `2 = b`) to `CompiledProg.wide_operands`, queried via `CompiledProg.resolve_wide` (binary search).
- `CallArgDesc` stores `slot: u32` directly (no `u16` cap); `CallSite` stores `aux_off: u32`, `argc: u32`, `ret_bank: u8`, `ret_reg: u32` (`NO_RET_REG = 0xffff_ffff`).
- `NumLoopPlan` defaults to `f64` unless integer range and `-0.0` safety are proved. When `i64` is used, `deopt_entries: Vec<DeoptPoint>` maps each failing `loop_pc` to the exact failing `target_main_pc` in the `f64` mirror without writing the failing instruction's destination (zero double-execution).
- Prefiltering separates `may_skip: Prefilter` (necessary condition for any observable side effect; `match()` is always impure) from `guard_equivalent: bool` (`true` only for a single non-range main rule whose entire guard is pure and exact).

## 3. Leaf Module Entry Points

- **`num.blood`:** `NumParse`, `parse_awk_num_bytes`, `parse_prefix_f64`, `parse_field_f64_fast`, `awk_mod`, `fmt_i64_into`, `fmt_u64_into`, `format_awk_num_into`, `format_float_spec_into`.
- **`fmt.blood`:** `FmtCache` (`new`, `get_or_compile`, `is_live`, `pin`, `unpin`), `fmt_compile`, `fmt_render_with_rec`.
- **`array.blood`:** `ArrKey`, `AwkArray` (`new`, `len`, `contains`, `get`, `get_or_vivify`, `set`, `add_num`, `delete_key`, `clear`, `iter_begin`, `iter_next_idx`, `copy_key_into`, `iter_end`), `ArrayPool` (`new`, `alloc`, `release`).
- **`regex_ere.blood`:** `MatchSpan`, `AwkRegex`, `RegexCache` (`new`, `get_or_compile`, `is_live`, `pin`, `unpin`, `find_from`), `translate_ere`, `compile_ere`, `ere_subst_into`, `extract_regex_prefilter`.
- **`record.blood`:** `FieldRef`, `ReaderSource`, `InputReader` (`closed`, `from_stdin`, `from_mem`, `close`, `reset_source`, `next_record`), `RecordState` (`new`, `reset`, `detach_rec0`, `ensure_field`, `ensure_rec0`), `pin_slot`.
- **`streams.blood`:** `OutBuf` (`new`, `flush_pending_borrow`), `OutFileEntry`, `OutPipeEntry`, `InStreamEntry`, `StreamTable` (`new`, `flush_stdout`, `flush_all`, `write_redir`, `close_named`, `run_system`, `close_all`).
- **`parser.blood`:** `parse_program_safe`.
- **`opt.blood`:** `CompileOpts`, `compile_and_optimize`.
- **`vm.blood`:** `ExecPhase`, `CallFrame`, `Vm` (`new`, `run`, `close`).
- **`vm/record.blood`:** `Vm` (`before_record_clobber`, `init_cli_args`, `set_fs`, `assign_named_var`).
- **`main.blood`:** `VERSION_TRIPLE`, `VERSION`, `exec_raw_args`, `exec_raw_args_seeded`, `exec_raw_args_sandboxed`, `program_argv0`, `main`.
