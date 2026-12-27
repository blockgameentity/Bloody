# LLVM emission

- Layout is decided once in `compiler/codegen/layout.blood`; call ABI decisions live in `compiler/codegen/abi.blood`'s `FnAbi`, rendered here through `render_*_abi`.
- Render parameter, return, and sret attributes through `render_*_abi` / `render_sret_arg`.
- `SretAccess.Writable` is for C aggregate calls/declarations; callbacks retain their existing attributes.
- No boolean mode parameters: name the fact with an enum. `blood lint` holds the rules that can be checked; there is no fixed line or parameter cap.
- Shared flat-block and loop queries belong to `metadata/loops.blood` (with `backedges`, `loop_attachments`, and their public types/constants in `metadata.blood`).
- Writers state what they wrote: a typed definition's loop fact (`IrFnDef.looped`, `IrGlueHead.looped`), a text definition's `align 64` in its own header (`loop_align`), and the runtime unit's linkage word (`link`). Nothing reads emitted text back to learn either; an inline loop sets `fe.looped` (or `Tramp.looped`/`TagWalk.looped`) where it writes the back edge.
- `BirModule` uses unified `@derive(bind.Pack)` BIR wire v31 (`BirWireEnvelope`, `BirPackedFunction`, `BirFrames`); `BirModule.refs` is typed `BirRef`. Read a def's role through `EmitMemo.syms` (built once by `build_emit_syms` in `LlvmEmitMode.Unit` or `build_module_emit_syms` in `LlvmEmitMode.Module`), `ref_symbol_or_gap`, `bir_ref_layout`, or `nominal_hex`; never spell a name from another role's words or conflate `LlvmEmitMode` with symbol availability.
- Target 32-bit WASM32 flows through the shared spine via `CAbi.Wasm32`, `WasmSimd128`, the freestanding 32-bit runtime `compiler/llvm/runtime/freestanding.blood`, and its Wasm32 page source `compiler/llvm/runtime/wasm.blood`.
- Preserve emitted LLVM bytes when consolidating code; attribute order and whitespace count.
- `Emit` owns shared output, ABI memo, metadata and glue; `FnEmit` owns one function walk.
- Pass scoped state to body and call emitters (`Emit` + `FnEmit`).
- Frame debug locations and bounds, register storage, dropping and copies use typed policies.
- A shard of many units over one set of tables (a comptime library) emits through one `UnitShardBatch` (`prepare_unit_shard_batch`, `emit_fn_unit_in_batch`, `unit_const_rows_in_batch`): tables are checked, laid out and indexed once, and each unit writes the bytes `emit_fn_unit_in_shard` / `unit_const_rows` would. A unit hands back everything it borrowed from the batch (its stub, escape answers, effect and cleared result-enum layout refs) on success and on failure. The runtime helpers' records, which every unit carries, are claimed once (`RtClaims`); a unit claims only its other records, against them and its own.
- `emit_fn_unit_in_shard` and `unit_entry_ir_tracked` return `UnitEmission` (shard `rows` or entry `ir`) with `EmitMeta` (TLS and shared-definition digests recorded by their writers). Runtime declarations are the unit's `rt_decls` rows (picked from `runtime_decls(RtMode)` by `needed_unit_rt_syms`); `push_tracked_rt_decls` keeps a TLS row only when `EmitMeta` records it and fails `BodyGap` when the body reads a runtime TLS symbol the rows leave out.
