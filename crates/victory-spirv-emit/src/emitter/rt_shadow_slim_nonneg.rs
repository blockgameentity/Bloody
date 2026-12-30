//! Sound `[0, 0x7FFF_FFFF]` non-negativity dataflow for [`super::rt_shadow_slim`].

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_BITCAST, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT, OP_EXT_INST, OP_SELECT};

const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;

const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_SMAX: u32 = 42;
const GLSL_UCLAMP: u32 = 44;
const GLSL_SCLAMP: u32 = 45;

/// Computes the set of 32-bit int/uint value IDs guaranteed to lie in `[0, 0x7FFF_FFFF]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_nonneg(
    glsl: u32,
    u32_ty: u32,
    i32_ty: u32,
    const_bits: &HashMap<u32, u32>,
    type_of: &HashMap<u32, u32>,
    defs: &HashMap<u32, Vec<u32>>,
) -> HashSet<u32> {
    let is_i32_like = |ty: u32| (u32_ty != 0 && ty == u32_ty) || (i32_ty != 0 && ty == i32_ty);
    let const_int = |id: u32| const_bits.get(&id).copied();

    let mut nonneg: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_bits {
        if bits & 0x8000_0000 == 0 {
            nonneg.insert(id);
        }
    }
    let mut field_sources: HashMap<(u32, u32), Vec<u32>> = HashMap::default();
    for (&id, iw) in defs {
        if (iw[0] & 0xffff) == OP_COMPOSITE_CONSTRUCT && iw.len() >= 3 {
            for (fi, &src) in iw[3..].iter().enumerate() {
                field_sources.entry((id, fi as u32)).or_default().push(src);
            }
        }
    }
    for _ in 0..10 {
        let mut changed = false;
        for (&id, iw) in defs {
            if nonneg.contains(&id) || iw.len() < 3 || !is_i32_like(iw[1]) {
                continue;
            }
            let op = iw[0] & 0xffff;
            let ok = match op {
                OP_COPY_OBJECT | OP_BITCAST if iw.len() == 4 => {
                    is_i32_like(*type_of.get(&iw[3]).unwrap_or(&0)) && nonneg.contains(&iw[3])
                }
                OP_EXT_INST if iw.len() >= 7 && iw[3] == glsl => match iw[4] {
                    GLSL_SMAX | GLSL_UMIN => nonneg.contains(&iw[5]) || nonneg.contains(&iw[6]),
                    GLSL_SMIN => nonneg.contains(&iw[5]) && nonneg.contains(&iw[6]),
                    GLSL_SCLAMP if iw.len() >= 8 => nonneg.contains(&iw[6]),
                    GLSL_UCLAMP if iw.len() >= 8 => nonneg.contains(&iw[7]),
                    _ => false,
                },
                OP_BITWISE_AND if iw.len() == 5 => nonneg.contains(&iw[3]) || nonneg.contains(&iw[4]),
                OP_SHR_L if iw.len() == 5 => const_int(iw[4]).is_some_and(|s| (s & 31) >= 1),
                OP_BFE_U if iw.len() == 6 => const_int(iw[5]).is_some_and(|c| c <= 31),
                OP_SELECT if iw.len() == 6 => nonneg.contains(&iw[4]) && nonneg.contains(&iw[5]),
                OP_PHI if iw.len() >= 5 && (iw.len() - 3) % 2 == 0 => {
                    iw[3..].as_chunks::<2>().0.iter().all(|&[v, _]| nonneg.contains(&v))
                }
                OP_COMPOSITE_EXTRACT if iw.len() == 5 => {
                    struct_field_all_nonneg(defs, &field_sources, &nonneg, iw[3], iw[4], 0)
                }
                _ => false,
            };
            if ok {
                nonneg.insert(id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    nonneg
}

fn struct_field_all_nonneg(
    defs: &HashMap<u32, Vec<u32>>,
    field_sources: &HashMap<(u32, u32), Vec<u32>>,
    nonneg: &HashSet<u32>,
    s: u32,
    fi: u32,
    depth: u32,
) -> bool {
    if depth > 4 {
        return false;
    }
    if let Some(srcs) = field_sources.get(&(s, fi)) {
        return !srcs.is_empty() && srcs.iter().all(|v| nonneg.contains(v));
    }
    let Some(iw) = defs.get(&s) else { return false };
    if (iw[0] & 0xffff) == OP_PHI && iw.len() >= 5 && (iw.len() - 3) % 2 == 0 {
        return iw[3..]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&[v, _]| struct_field_all_nonneg(defs, field_sources, nonneg, v, fi, depth + 1));
    }
    false
}
