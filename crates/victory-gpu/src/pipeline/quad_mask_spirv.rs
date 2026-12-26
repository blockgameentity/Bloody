//! The quad-masked variant of a pixel module (`super::quad_mask`).
//!
//! Console semantics: `OMSetSampleMaskX(mask)` gives each pixel of an aligned
//! 2x2 quad 16 sample bits, in the order (x even, y even), (x odd, y even),
//! (x even, y odd), (x odd, y odd). The title cross-fades an object's LODs by
//! drawing the old and the new one with complementary masks. Host targets have
//! one sample, so a pixel is kept when its **sample 0** bit is set.
//!
//! Coverage does not stop a pixel shader on the console: the quad's other lanes keep their
//! derivatives. So a left-out pixel is *demoted* to a helper (no colour, depth or memory writes,
//! still there for `ddx`/`ddy`), and killed only on a device without that feature.
//!
//! Ported from vodka (skuza-oss/vodka, GPL-3.0): `crates/larp-gpu/src/draw.rs`
//! (`set_quad_mask`, `quad_pipeline`, `masked_out`) and
//! `crates/larp-shader/src/emit/{mod.rs,lower.rs}` (`translate_quad_masked`,
//! `quad_mask_ps`, `USER_QUAD_MASK`): a pixel whose bit is clear is killed
//! before the program writes anything, and early depth is dropped so a killed
//! pixel never writes depth. Vodka rewrites HLSL; here the same test is
//! spliced into the SPIR-V entry block as words (as `dual_source_spirv` does),
//! so the translator's fingerprint and every cached translation stay as they are.
//!
//! The kept-pixel set is a constant of the variant (4 bits of the mask), so each
//! mask value is its own module: the title uses a handful (the LOD fade steps).
//! [`DYNAMIC`] reads the left-out set from a push-constant word instead: one module.

use super::quad_mask::DYNAMIC;

const MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONVERT_F_TO_U: u32 = 109;
const OP_IEQUAL: u32 = 170;
const OP_INOT_EQUAL: u32 = 171;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_PHI: u32 = 245;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_KILL: u32 = 252;
const OP_BRANCH: u32 = 249;
const OP_CAPABILITY: u32 = 17;
const OP_EXTENSION: u32 = 10;
const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;
const CAPABILITY_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
const DEMOTE_EXTENSION: &str = "SPV_EXT_demote_to_helper_invocation";
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_OFFSET: u32 = 35;
const BUILTIN_FRAG_COORD: u32 = 15;
const EXECUTION_MODEL_FRAGMENT: u32 = 4;
const EXECUTION_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const STORAGE_INPUT: u32 = 1;
const STORAGE_PUSH_CONSTANT: u32 = 9;
/// From this version on an entry point lists every global it uses, not only its inputs and outputs.
const VERSION_1_4: u32 = 0x0001_0400;

type Span = std::ops::Range<usize>;

fn word(op: u32, len: usize) -> u32 {
    (len as u32) << 16 | op
}

/// `spirv` as the variant that keeps only the pixels whose bit is set in
/// `pixels` (bit `(x & 1) | (y & 1) << 1`), or with [`DYNAMIC`] those whose bit is
/// clear in the push-constant word: `Ok(None)` when it is not a
/// fragment module or has already been masked, `Err` when it is not a module
/// this rewrite understands.
pub(crate) fn masked(spirv: &[u8], pixels: u8, demote: bool) -> Result<Option<Vec<u8>>, String> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return Err(format!("{} bytes is not a module", spirv.len()));
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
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
    let op = |s: &Span| words[s.start] & 0xffff;
    let Some(entry) = spans.iter().find(|s| op(s) == OP_ENTRY_POINT && words[s.start + 1] == EXECUTION_MODEL_FRAGMENT)
    else {
        return Ok(None);
    };
    let entry_function = words[entry.start + 2];
    let first_function = spans.iter().position(|s| op(s) == OP_FUNCTION).ok_or("no function")?;
    let function = spans[first_function..]
        .iter()
        .position(|s| op(s) == OP_FUNCTION && words[s.start + 2] == entry_function)
        .map(|k| k + first_function)
        .ok_or("the entry function is not in the module")?;
    // The entry block: its label, then the variables a block opens with.
    let label = spans[function..].iter().position(|s| op(s) == OP_LABEL).map(|k| k + function).ok_or("no entry block")?;
    let entry_label = words[spans[label].start + 1];
    let mut split = label + 1;
    while spans.get(split).is_some_and(|s| op(s) == OP_VARIABLE) {
        split += 1;
    }
    if spans.get(split).is_none() {
        return Err("the entry block ends after its variables".to_owned());
    }
    // The first type, constant or global variable: annotations go before it.
    let first_type = spans.iter().position(|s| matches!(op(s), 19..=52 | OP_VARIABLE)).unwrap_or(first_function);

    let find_type = |code: u32, len: usize, matches: &dyn Fn(&[u32]) -> bool| -> Option<u32> {
        spans[..first_function].iter().find(|s| op(s) == code && s.len() == len && matches(&words[s.start..s.end])).map(|s| words[s.start + 1])
    };
    let mut bound = words[3];
    let mut new_id = || {
        bound += 1;
        bound - 1
    };
    let mut globals: Vec<u32> = Vec::new();
    let mut ty_float = find_type(OP_TYPE_FLOAT, 3, &|w| w[2] == 32);
    if ty_float.is_none() {
        let id = new_id();
        globals.extend([word(OP_TYPE_FLOAT, 3), id, 32]);
        ty_float = Some(id);
    }
    let ty_float = ty_float.unwrap();
    let mut ty_uint = find_type(OP_TYPE_INT, 4, &|w| w[2] == 32 && w[3] == 0);
    if ty_uint.is_none() {
        let id = new_id();
        globals.extend([word(OP_TYPE_INT, 4), id, 32, 0]);
        ty_uint = Some(id);
    }
    let ty_uint = ty_uint.unwrap();
    let mut ty_bool = find_type(OP_TYPE_BOOL, 2, &|_| true);
    if ty_bool.is_none() {
        let id = new_id();
        globals.extend([word(OP_TYPE_BOOL, 2), id]);
        ty_bool = Some(id);
    }
    let ty_bool = ty_bool.unwrap();
    let mut ty_vec4 = find_type(OP_TYPE_VECTOR, 4, &|w| w[2] == ty_float && w[3] == 4);
    if ty_vec4.is_none() {
        let id = new_id();
        globals.extend([word(OP_TYPE_VECTOR, 4), id, ty_float, 4]);
        ty_vec4 = Some(id);
    }
    let ty_vec4 = ty_vec4.unwrap();

    // FragCoord: the variable the module already reads, else a new one.
    let builtin_ids: Vec<u32> = spans
        .iter()
        .filter(|s| op(s) == OP_DECORATE && s.len() == 4 && words[s.start + 2] == DECORATION_BUILTIN)
        .filter(|s| words[s.start + 3] == BUILTIN_FRAG_COORD)
        .map(|s| words[s.start + 1])
        .collect();
    let existing = spans[..first_function]
        .iter()
        .find(|s| op(s) == OP_VARIABLE && s.len() >= 4 && words[s.start + 3] == STORAGE_INPUT && builtin_ids.contains(&words[s.start + 2]))
        .map(|s| words[s.start + 2]);
    let (frag, new_variable) = match existing {
        Some(v) => (v, false),
        None => {
            let ptr = match find_type(OP_TYPE_POINTER, 4, &|w| w[2] == STORAGE_INPUT && w[3] == ty_vec4) {
                Some(p) => p,
                None => {
                    let id = new_id();
                    globals.extend([word(OP_TYPE_POINTER, 4), id, STORAGE_INPUT, ty_vec4]);
                    id
                }
            };
            let v = new_id();
            globals.extend([word(OP_VARIABLE, 4), ptr, v, STORAGE_INPUT]);
            (v, true)
        }
    };
    let (c0, c1, cmask) = (new_id(), new_id(), new_id());
    for (id, value) in [(c0, 0), (c1, 1)] {
        globals.extend([word(OP_CONSTANT, 4), ty_uint, id, value]);
    }
    // `cmask`: the kept set as a constant, or the left-out set read from the push word.
    let dynamic = pixels == DYNAMIC;
    let mut annotations: Vec<u32> = Vec::new();
    let mut read_mask: Vec<u32> = Vec::new();
    let mut interface: Vec<u32> = if new_variable { vec![frag] } else { Vec::new() };
    if dynamic {
        // A module may have one push-constant block; the emitter's pixel programs have none.
        if spans[..first_function].iter().any(|s| op(s) == OP_VARIABLE && words[s.start + 3] == STORAGE_PUSH_CONSTANT) {
            return Err("the module has a push-constant block of its own".to_owned());
        }
        let [block, ptr_block, ptr_uint, var, at] = [(); 5].map(|()| new_id());
        annotations.extend([word(OP_DECORATE, 3), block, DECORATION_BLOCK]);
        annotations.extend([
            word(OP_MEMBER_DECORATE, 5),
            block,
            0,
            DECORATION_OFFSET,
            victory_vulkan::command::QUAD_MASK_OFFSET,
        ]);
        globals.extend([word(OP_TYPE_STRUCT, 3), block, ty_uint]);
        globals.extend([word(OP_TYPE_POINTER, 4), ptr_block, STORAGE_PUSH_CONSTANT, block]);
        globals.extend([word(OP_TYPE_POINTER, 4), ptr_uint, STORAGE_PUSH_CONSTANT, ty_uint]);
        globals.extend([word(OP_VARIABLE, 4), ptr_block, var, STORAGE_PUSH_CONSTANT]);
        read_mask.extend([word(OP_ACCESS_CHAIN, 5), ptr_uint, at, var, c0]);
        read_mask.extend([word(OP_LOAD, 4), ty_uint, cmask, at]);
        if words[1] >= VERSION_1_4 {
            interface.push(var);
        }
    } else {
        globals.extend([word(OP_CONSTANT, 4), ty_uint, cmask, u32::from(pixels & 0xf)]);
    }
    let kept_when = if dynamic { OP_IEQUAL } else { OP_INOT_EQUAL };
    let ids: Vec<u32> = (0..11).map(|_| new_id()).collect();
    let [fc, fx, fy, xi, yi, x1, y1, y2, pl, sh, b] = ids[..] else { unreachable!() };
    let (keep, kill, cont) = (new_id(), new_id(), new_id());
    let leave: Vec<u32> = if demote {
        vec![word(OP_DEMOTE_TO_HELPER_INVOCATION, 1), word(OP_BRANCH, 2), cont]
    } else {
        vec![word(OP_KILL, 1)]
    };
    // The module declares neither yet (the emitter never demotes).
    let declare = demote
        && !spans.iter().any(|s| op(s) == OP_CAPABILITY && words[s.start + 1] == CAPABILITY_DEMOTE_TO_HELPER_INVOCATION);
    let after_capabilities = spans.iter().position(|s| op(s) != OP_CAPABILITY).unwrap_or(0);
    #[rustfmt::skip]
    let code: Vec<u32> = [
        &[word(OP_LOAD, 4), ty_vec4, fc, frag][..],
        &[word(OP_COMPOSITE_EXTRACT, 5), ty_float, fx, fc, 0],
        &[word(OP_COMPOSITE_EXTRACT, 5), ty_float, fy, fc, 1],
        &[word(OP_CONVERT_F_TO_U, 4), ty_uint, xi, fx],
        &[word(OP_CONVERT_F_TO_U, 4), ty_uint, yi, fy],
        &[word(OP_BITWISE_AND, 5), ty_uint, x1, xi, c1],
        &[word(OP_BITWISE_AND, 5), ty_uint, y1, yi, c1],
        &[word(OP_SHIFT_LEFT_LOGICAL, 5), ty_uint, y2, y1, c1],
        &[word(OP_BITWISE_OR, 5), ty_uint, pl, x1, y2],
        &read_mask,
        &[word(OP_SHIFT_RIGHT_LOGICAL, 5), ty_uint, sh, cmask, pl],
        &[word(OP_BITWISE_AND, 5), ty_uint, b, sh, c1],
        &[word(kept_when, 5), ty_bool, keep, b, c0],
        &[word(OP_SELECTION_MERGE, 3), cont, 0],
        &[word(OP_BRANCH_CONDITIONAL, 4), keep, cont, kill],
        &[word(OP_LABEL, 2), kill],
        &leave,
        &[word(OP_LABEL, 2), cont],
    ]
    .concat();

    let mut out: Vec<u32> = words[..5].to_vec();
    out[3] = bound;
    for (k, s) in spans.iter().enumerate() {
        let w = &words[s.clone()];
        if k == 0 && declare {
            out.extend([word(OP_CAPABILITY, 2), CAPABILITY_DEMOTE_TO_HELPER_INVOCATION]);
        }
        if k == after_capabilities && declare {
            let mut name = DEMOTE_EXTENSION.as_bytes().to_vec();
            name.resize((name.len() / 4 + 1) * 4, 0);
            out.push(word(OP_EXTENSION, 1 + name.len() / 4));
            out.extend(name.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        }
        if k == first_type {
            if new_variable {
                out.extend([word(OP_DECORATE, 4), frag, DECORATION_BUILTIN, BUILTIN_FRAG_COORD]);
            }
            out.extend_from_slice(&annotations);
        }
        if k == first_function {
            out.extend_from_slice(&globals);
        }
        if k == split {
            out.extend_from_slice(&code);
        }
        match op(s) {
            OP_ENTRY_POINT if s.start == entry.start => {
                out.push(word(OP_ENTRY_POINT, w.len() + interface.len()));
                out.extend_from_slice(&w[1..]);
                out.extend_from_slice(&interface);
            }
            // A pixel killed here must not write depth: no early test.
            OP_EXECUTION_MODE if w[2] == EXECUTION_MODE_EARLY_FRAGMENT_TESTS && w[1] == entry_function => {}
            // The entry block now ends at the mask's branch: what it led to is reached from `cont`.
            OP_PHI => {
                out.extend_from_slice(&w[..3]);
                out.extend(w[3..].chunks(2).flat_map(|p| [p[0], if p[1] == entry_label { cont } else { p[1] }]));
            }
            _ => out.extend_from_slice(w),
        }
    }
    Ok(Some(out.iter().flat_map(|w| w.to_le_bytes()).collect()))
}

#[cfg(test)]
#[path = "quad_mask_spirv_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "quad_mask_kept_tests.rs"]
mod kept_tests;
