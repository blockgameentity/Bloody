//! The dual-source variant of a pixel module (`super::dual_source`).
//!
//! On the console a pixel program that the blend state pairs with `SRC1_*`
//! factors exports `mrt0` and `mrt1`, and the CB takes `mrt1` as source 1 of
//! target 0 (`CB_BLEND0_CONTROL` names the factors; nothing in the program
//! says so). The emitter declares `mrt<k>` as the output at `Location k`
//! whatever the blend, so in Vulkan source 1 was undefined.
//!
//! The translation is cached by shader, before any pipeline's blend is known,
//! so the variant is made per pipeline here (as `integer_inputs` retypes vertex
//! inputs): the output at `Location 1` becomes `Location 0, Index 1` (Vulkan's
//! second blend input), and outputs at `Location 2` and up, which a dual-source
//! draw may not statically use (`VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239`;
//! `maxFragmentDualSrcAttachments` is 1 everywhere), become `Private` variables:
//! their stores stay legal and write nowhere. A module without outputs at both
//! `Location 0` and `Location 1` is left as it is.
//!
//! Words, not a SPIR-V library: this lives in `victory-gpu` so the translator's
//! fingerprint (`victory-shaders/build.rs`: `victory-shader`, `-spirv`,
//! `-spirv-emit`) and so every cached translation stay as they are.

const MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_POINTER: u32 = 32;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_PTR_ACCESS_CHAIN: u32 = 67;
const OP_COPY_MEMORY: u32 = 63;
const OP_DECORATE: u32 = 71;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_INDEX: u32 = 32;
const EXECUTION_MODEL_FRAGMENT: u32 = 4;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_PRIVATE: u32 = 6;

/// One instruction's word range.
type Span = std::ops::Range<usize>;

fn op(words: &[u32], s: &Span) -> u32 {
    words[s.start] & 0xffff
}

/// `spirv` as the dual-source variant (see the module notes): `Ok(None)` when
/// it is not a fragment shader with outputs at both `Location 0` and
/// `Location 1`, or already has an `Index` decoration; `Err` when it is not a
/// module or an output to demote is used through a pointer other than whole
/// loads and stores.
pub(crate) fn as_dual_source(spirv: &[u8]) -> Result<Option<Vec<u8>>, String> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return Err(format!("{} bytes is not a module", spirv.len()));
    }
    let mut words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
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
    let fragment = spans.iter().any(|s| op(&words, s) == OP_ENTRY_POINT && words[s.start + 1] == EXECUTION_MODEL_FRAGMENT);
    let decorations = || spans.iter().filter(|s| op(&words, s) == OP_DECORATE && s.len() >= 3);
    if !fragment || decorations().any(|s| words[s.start + 2] == DECORATION_INDEX) {
        return Ok(None);
    }
    // `(variable, its pointer type)` of every `Output` variable.
    let outputs: Vec<(u32, u32)> = spans
        .iter()
        .filter(|s| op(&words, s) == OP_VARIABLE && s.len() >= 4 && words[s.start + 3] == STORAGE_OUTPUT)
        .map(|s| (words[s.start + 2], words[s.start + 1]))
        .collect();
    let located: Vec<(u32, u32)> = decorations()
        .filter(|s| s.len() == 4 && words[s.start + 2] == DECORATION_LOCATION)
        .map(|s| (words[s.start + 1], words[s.start + 3]))
        .filter(|(id, _)| outputs.iter().any(|(v, _)| v == id))
        .collect();
    let at_location = |n: u32| located.iter().find(|(_, l)| *l == n).map(|(id, _)| *id);
    let (Some(_), Some(second)) = (at_location(0), at_location(1)) else {
        return Ok(None);
    };
    let demoted: Vec<u32> = located.iter().filter(|(_, l)| *l >= 2).map(|(id, _)| *id).collect();
    // A demoted variable keeps its pointee and changes storage class, so a pointer derived
    // from it (an access chain) would keep the `Output` type: refused rather than left invalid.
    let first_function = spans.iter().position(|s| op(&words, s) == OP_FUNCTION).unwrap_or(spans.len());
    for s in &spans[first_function..] {
        let base = match op(&words, s) {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN => words.get(s.start + 3),
            OP_COPY_MEMORY => words.get(s.start + 2),
            _ => None,
        };
        if let Some(id) = base.filter(|id| demoted.contains(id)) {
            return Err(format!("output %{id} at Location >= 2 is used through a derived pointer"));
        }
    }
    // `Private` pointer types for the demoted variables' pointees, new ids past the bound.
    let mut bound = words[3];
    let mut private_of: Vec<(u32, u32, Option<Vec<u32>>)> = Vec::new(); // (output ptr, private ptr, new instruction)
    for &(_, output_ptr) in outputs.iter().filter(|(v, _)| demoted.contains(v)) {
        if private_of.iter().any(|(o, _, _)| *o == output_ptr) {
            continue;
        }
        let Some(pointee) = spans
            .iter()
            .find(|s| op(&words, s) == OP_TYPE_POINTER && s.len() == 4 && words[s.start + 1] == output_ptr)
            .map(|s| words[s.start + 3])
        else {
            return Err(format!("no pointer type %{output_ptr}"));
        };
        let existing = spans
            .iter()
            .find(|s| {
                op(&words, s) == OP_TYPE_POINTER
                    && s.len() == 4
                    && words[s.start + 2] == STORAGE_PRIVATE
                    && words[s.start + 3] == pointee
            })
            .map(|s| words[s.start + 1]);
        match existing {
            Some(id) => private_of.push((output_ptr, id, None)),
            None => {
                private_of.push((output_ptr, bound, Some(vec![4 << 16 | OP_TYPE_POINTER, bound, STORAGE_PRIVATE, pointee])));
                bound += 1;
            }
        }
    }
    // Private variables belong in an entry point's interface from SPIR-V 1.4 on, and not before.
    let interface_keeps_private = words[1] >= 0x0001_0400;
    words[3] = bound;
    let mut out: Vec<u32> = words[..5].to_vec();
    for s in &spans {
        let w = &words[s.clone()];
        match op(&words, s) {
            OP_ENTRY_POINT if !interface_keeps_private && !demoted.is_empty() => {
                // Model, function, the name (a literal string ending in a zero byte), interface ids.
                let name_end = (3..w.len()).find(|&k| w[k].to_le_bytes().contains(&0)).map_or(w.len(), |k| k + 1);
                let kept: Vec<u32> = w[name_end..].iter().copied().filter(|id| !demoted.contains(id)).collect();
                out.push(((name_end + kept.len()) as u32) << 16 | OP_ENTRY_POINT);
                out.extend_from_slice(&w[1..name_end]);
                out.extend(kept);
            }
            OP_TYPE_POINTER if w.len() == 4 => {
                out.extend_from_slice(w);
                if let Some((_, _, Some(new))) = private_of.iter().find(|(o, _, _)| *o == w[1]) {
                    out.extend_from_slice(new);
                }
            }
            OP_VARIABLE if w.len() >= 4 && demoted.contains(&w[2]) => {
                let private = private_of.iter().find(|(o, _, _)| *o == w[1]).map(|(_, p, _)| *p).unwrap_or(w[1]);
                out.extend_from_slice(&[w[0], private, w[2], STORAGE_PRIVATE]);
                out.extend_from_slice(&w[4..]);
            }
            // A demoted variable has no location; the second output's moves to 0, index 1.
            OP_DECORATE if w.len() >= 3 && demoted.contains(&w[1]) => {}
            OP_DECORATE if w.len() == 4 && w[1] == second && w[2] == DECORATION_LOCATION => {
                out.extend_from_slice(&[w[0], second, DECORATION_LOCATION, 0]);
                out.extend_from_slice(&[4 << 16 | OP_DECORATE, second, DECORATION_INDEX, 1]);
            }
            _ => out.extend_from_slice(w),
        }
    }
    Ok(Some(out.iter().flat_map(|w| w.to_le_bytes()).collect()))
}

#[cfg(test)]
#[path = "dual_source_spirv_tests.rs"]
pub(crate) mod tests;
