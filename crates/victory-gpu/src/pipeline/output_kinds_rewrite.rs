//! Per-pipeline SPIR-V rewrite that aligns a fragment module's `Output`
//! variables with the numeric class (`Float`/`Uint`/`Sint`) of their color
//! attachments using `OpBitcast` (matching RDNA2 raw-bit `exp mrtN` export
//! semantics).
//!
//! On the console, `exp mrt0` writes raw 32-bit GPR bits to the bound render
//! target regardless of format; the emitter types each output from `PSV0`
//! (`victory_spirv_emit::psv_rows::color_kind`). Some shaders (e.g.
//! `PS_Trail_Static_Geo` `3f751f85a5a195da`, `PS_Decal_Dynamic`
//! `98dc1d7a33e61b48`, `PS_Decal_Hybrid_Gpu` `397f35753ee1fd08`) are bound
//! both in the float G-buffer pass (`[43, 37, 37, 37, 37, 37]`) and in the
//! uint `VfxVBuffer` pass (`[107]`, `R32G32B32A32_UINT`). Writing `vec4<f32>`
//! to a `*_UINT` attachment is undefined behavior in Vulkan.
//!
//! This module performs a pure word-level rewrite (matching
//! `dual_source_spirv.rs` and `quad_mask_spirv.rs`): it lives in
//! `victory-gpu`, so translator fingerprints and cached translations remain
//! unchanged.

use rustc_hash::FxHashMap;

use super::{Kind, class};

const MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_BITCAST: u32 = 124;
const DECORATION_LOCATION: u32 = 30;
const EXECUTION_MODEL_FRAGMENT: u32 = 4;
const STORAGE_OUTPUT: u32 = 3;

type Span = std::ops::Range<usize>;

#[inline]
fn word(op: u32, len: usize) -> u32 {
    (len as u32) << 16 | op
}

#[inline]
fn op_of(words: &[u32], s: &Span) -> u32 {
    words[s.start] & 0xffff
}

#[derive(Clone, Copy, Debug)]
struct ScalarInfo {
    kind: Kind,
    width: u32,
}

#[derive(Clone, Copy, Debug)]
struct Rewrite {
    var_id: u32,
    location: u32,
    count: Option<u32>,
    want: Kind,
    new_val_ty: u32,
    new_ptr_ty: u32,
}

/// Rewrites any fragment `Output` variable whose numeric class differs from
/// its attachment in `color` to match `color[location]`, inserting `OpBitcast`
/// immediately before each whole `OpStore` to that variable.
///
/// Returns `Ok(None)` when the module is not a fragment shader or all attached
/// outputs already match their attachment class. Returns `Err` if the bytes
/// are not a valid SPIR-V module, a mismatching output is not 32-bit, or a
/// mismatching output is used by an instruction other than a whole `OpStore`.
pub(crate) fn match_attachments(spirv: &[u8], color: &[i32]) -> Result<Option<Vec<u8>>, String> {
    if !spirv.len().is_multiple_of(4) || spirv.len() < 20 {
        return Err(format!("{} bytes is not a SPIR-V module", spirv.len()));
    }
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != MAGIC {
        return Err("no SPIR-V magic".to_owned());
    }
    let mut spans: Vec<Span> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return Err(format!("an instruction at word {at} claims {n} words"));
        }
        spans.push(at..at + n);
        at += n;
    }
    let first_function = spans
        .iter()
        .position(|s| op_of(&words, s) == OP_FUNCTION)
        .unwrap_or(spans.len());

    let mut fragment = false;
    let mut location: FxHashMap<u32, u32> = FxHashMap::default();
    let mut scalars: FxHashMap<u32, ScalarInfo> = FxHashMap::default();
    let mut vectors: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
    let mut out_ptrs: FxHashMap<u32, u32> = FxHashMap::default();
    let mut existing_scalar: FxHashMap<Kind, (usize, u32)> = FxHashMap::default();
    let mut existing_vec: FxHashMap<(u32, u32), (usize, u32)> = FxHashMap::default();
    let mut existing_out_ptr: FxHashMap<u32, (usize, u32)> = FxHashMap::default();
    let mut out_vars: Vec<(usize, u32, u32)> = Vec::new();

    for (idx, s) in spans[..first_function].iter().enumerate() {
        let w = &words[s.clone()];
        match (op_of(&words, s), w.len()) {
            (OP_ENTRY_POINT, 3..) => fragment |= w[1] == EXECUTION_MODEL_FRAGMENT,
            (OP_DECORATE, 4..) if w[2] == DECORATION_LOCATION => {
                location.insert(w[1], w[3]);
            }
            (OP_TYPE_INT, 4) => {
                let kind = if w[3] == 0 { Kind::Uint } else { Kind::Sint };
                scalars.insert(w[1], ScalarInfo { kind, width: w[2] });
                if w[2] == 32 {
                    existing_scalar.entry(kind).or_insert((idx, w[1]));
                }
            }
            (OP_TYPE_FLOAT, 3..) => {
                scalars.insert(w[1], ScalarInfo { kind: Kind::Float, width: w[2] });
                if w[2] == 32 {
                    existing_scalar.entry(Kind::Float).or_insert((idx, w[1]));
                }
            }
            (OP_TYPE_VECTOR, 4) => {
                vectors.insert(w[1], (w[2], w[3]));
                existing_vec.entry((w[2], w[3])).or_insert((idx, w[1]));
            }
            (OP_TYPE_POINTER, 4) if w[2] == STORAGE_OUTPUT => {
                out_ptrs.insert(w[1], w[3]);
                existing_out_ptr.entry(w[3]).or_insert((idx, w[1]));
            }
            (OP_VARIABLE, 4..) if w[3] == STORAGE_OUTPUT => {
                out_vars.push((idx, w[1], w[2]));
            }
            _ => {}
        }
    }
    if !fragment {
        return Ok(None);
    }

    let mut targets: Vec<(usize, u32, u32, Option<u32>, Kind)> = Vec::new();
    for &(span_idx, ptr_ty, var_id) in &out_vars {
        let Some(&loc) = location.get(&var_id) else { continue };
        let Some(&format) = color.get(loc as usize) else { continue };
        let want = class(format);
        let Some(&pointee) = out_ptrs.get(&ptr_ty) else { continue };
        let (elem_ty, count) = match vectors.get(&pointee) {
            Some(&(elem, cnt)) => (elem, Some(cnt)),
            None => (pointee, None),
        };
        let Some(&info) = scalars.get(&elem_ty) else { continue };
        if info.kind == want {
            continue;
        }
        if info.width != 32 {
            return Err(format!(
                "output %{var_id} at Location {loc} is {}-bit {:?}, cannot bitcast to 32-bit {want:?}",
                info.width, info.kind
            ));
        }
        targets.push((span_idx, var_id, loc, count, want));
    }
    if targets.is_empty() {
        return Ok(None);
    }

    // Ensure every use of a rewritten output variable in function bodies is a
    // whole `OpStore %var %val [...]`.
    let target_ids: FxHashMap<u32, u32> = targets.iter().map(|&(_, id, loc, _, _)| (id, loc)).collect();
    for s in &spans[first_function..] {
        let w = &words[s.clone()];
        let opcode = op_of(&words, s);
        if opcode == OP_STORE && w.len() >= 3 {
            if let Some(&loc) = target_ids.get(&w[2]) {
                return Err(format!(
                    "output %{} at Location {loc} is used as an OpStore value",
                    w[2]
                ));
            }
            for &operand in &w[3..] {
                if let Some(&loc) = target_ids.get(&operand) {
                    return Err(format!(
                        "output %{} at Location {loc} is used as an OpStore memory operand",
                        operand
                    ));
                }
            }
            continue;
        }
        for &operand in &w[1..] {
            if let Some(&loc) = target_ids.get(&operand) {
                return Err(format!(
                    "output %{} at Location {loc} is used by opcode {opcode}, not a whole OpStore",
                    operand
                ));
            }
        }
    }

    // Insert newly declared types and output pointers right before the first
    // rewritten `OpVariable`; only reuse existing types defined before that point
    // so forward references are impossible.
    let insert_types_at = targets.iter().map(|t| t.0).min().unwrap();
    let mut bound = words[3];
    let mut new_id = || {
        let id = bound;
        bound += 1;
        id
    };
    let mut new_decls: Vec<u32> = Vec::new();
    let mut scalar_cache: FxHashMap<Kind, u32> = existing_scalar
        .into_iter()
        .filter(|&(_, (idx, _))| idx < insert_types_at)
        .map(|(k, (_, id))| (k, id))
        .collect();
    let mut vec_cache: FxHashMap<(u32, u32), u32> = existing_vec
        .into_iter()
        .filter(|&(_, (idx, _))| idx < insert_types_at)
        .map(|(k, (_, id))| (k, id))
        .collect();
    let mut ptr_cache: FxHashMap<u32, u32> = existing_out_ptr
        .into_iter()
        .filter(|&(_, (idx, _))| idx < insert_types_at)
        .map(|(k, (_, id))| (k, id))
        .collect();

    let mut rewrites: FxHashMap<u32, Rewrite> = FxHashMap::default();
    for &(_, var_id, location, count, want) in &targets {
        let s_ty = match scalar_cache.get(&want).copied() {
            Some(id) => id,
            None => {
                let id = new_id();
                match want {
                    Kind::Float => new_decls.extend([word(OP_TYPE_FLOAT, 3), id, 32]),
                    Kind::Uint => new_decls.extend([word(OP_TYPE_INT, 4), id, 32, 0]),
                    Kind::Sint => new_decls.extend([word(OP_TYPE_INT, 4), id, 32, 1]),
                }
                scalar_cache.insert(want, id);
                id
            }
        };
        let new_val_ty = match count {
            None => s_ty,
            Some(cnt) => match vec_cache.get(&(s_ty, cnt)).copied() {
                Some(id) => id,
                None => {
                    let id = new_id();
                    new_decls.extend([word(OP_TYPE_VECTOR, 4), id, s_ty, cnt]);
                    vec_cache.insert((s_ty, cnt), id);
                    id
                }
            },
        };
        let new_ptr_ty = match ptr_cache.get(&new_val_ty).copied() {
            Some(id) => id,
            None => {
                let id = new_id();
                new_decls.extend([word(OP_TYPE_POINTER, 4), id, STORAGE_OUTPUT, new_val_ty]);
                ptr_cache.insert(new_val_ty, id);
                id
            }
        };
        rewrites.insert(
            var_id,
            Rewrite { var_id, location, count, want, new_val_ty, new_ptr_ty },
        );
    }

    // Reserve `OpBitcast` result IDs while emitting the output module.
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + new_decls.len() + 16);
    out.extend_from_slice(&words[..5]);
    for (idx, s) in spans.iter().enumerate() {
        if idx == insert_types_at {
            out.extend_from_slice(&new_decls);
        }
        let w = &words[s.clone()];
        match op_of(&words, s) {
            OP_VARIABLE if w.len() >= 4 && w[3] == STORAGE_OUTPUT => {
                if let Some(rw) = rewrites.get(&w[2]) {
                    debug_assert_eq!(rw.var_id, w[2]);
                    let _ = (rw.location, rw.count, rw.want);
                    out.extend_from_slice(&[w[0], rw.new_ptr_ty, w[2], w[3]]);
                    out.extend_from_slice(&w[4..]);
                } else {
                    out.extend_from_slice(w);
                }
            }
            OP_STORE if w.len() >= 3 => {
                if let Some(rw) = rewrites.get(&w[1]) {
                    let cast_id = new_id();
                    out.extend([word(OP_BITCAST, 4), rw.new_val_ty, cast_id, w[2]]);
                    out.extend_from_slice(&[w[0], w[1], cast_id]);
                    out.extend_from_slice(&w[3..]);
                } else {
                    out.extend_from_slice(w);
                }
            }
            _ => out.extend_from_slice(w),
        }
    }
    out[3] = bound;
    Ok(Some(out.iter().flat_map(|w| w.to_le_bytes()).collect()))
}
