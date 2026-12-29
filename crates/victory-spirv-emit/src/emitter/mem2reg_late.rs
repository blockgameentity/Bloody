//! Promotion of `Function` locals to SSA at the end of the pipeline (default on; `VICTORY_SPIRV_MEM2REG=0`,
//! `off` or `false` = off; keyed in both shader caches).
//!
//! `flag_pack`, `fn_mem_opt` and `scalar_opt` leave the locals whose value at a join depends on the path. This
//! runs [`super::mem2reg`] over what is left. A local is promoted only when its phis take no more words than its
//! loads and stores, and no local that some path reads before writing it is touched (it would become `OpUndef`).
//!
//! What it is for: smaller modules for the caches, `spirv-val` and the driver front end. **Not** GPU time: the
//! driver promotes these locals itself. 11 of the top kernels (RTX 4090, `victory shader-stats --cold`,
//! 2026-12-23) stay within 0.5 % SASS, inside what reordering the declarations alone moves (2 %). Timed on
//! call-free modules ([`super::call_free`]; gate G21, synthetic data, loops capped) five of six stay within 1 %, and
//! `CS_GenerateShadowMasks_NoHair` takes 11.2 us with it against 13.2 without, although its register count reads
//! 255 against 168: the driver then spills 7 KiB less to shared memory.
use victory_spirv::det::HashSet;

use super::mem2reg::run_in;
use super::reg_opt_meta::{
    OP_FUNCTION, OP_FUNCTION_END, OP_VARIABLE, SC_FUNCTION, collect_meta, fn_has_external_effect, parse_insts,
};

/// Applies [`run`] in place unless switched off.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !super::switch::default_on("VICTORY_SPIRV_MEM2REG") {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

/// The promoted module, when it is smaller.
pub(super) fn run(spirv: &[u8]) -> Option<Vec<u8>> {
    let out = run_in(spirv, Some(&functions_with_effect(spirv)?))?;
    (out.len() < spirv.len()).then_some(out)
}

/// Functions that write outside themselves or return a value. The locals of any other are its only visible
/// result (the emitter's own unit tests read registers there), as for `reg_opt` and `fn_mem_opt`.
fn functions_with_effect(spirv: &[u8]) -> Option<HashSet<u32>> {
    let words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let spans = parse_insts(&words)?;
    let mut meta = collect_meta(&words, &spans);
    let mut is_local = vec![false; meta.bound];
    let (mut funcs, mut open) = (Vec::new(), None);
    for (at, sp) in spans.iter().enumerate() {
        match sp.op {
            OP_FUNCTION => open = Some(at),
            OP_FUNCTION_END => funcs.push((open.take()?, at)),
            _ if open.is_none() => {}
            _ => {
                let ops = &words[sp.start + 1..sp.start + sp.words];
                if let Some(Some(1)) = victory_spirv::opt::defined_id_index(sp.op as u16)
                    && let &[ty, id, ..] = ops
                    && (id as usize) < meta.bound
                {
                    meta.res_type[id as usize] = ty;
                    is_local[id as usize] = sp.op == OP_VARIABLE && ops.get(2) == Some(&SC_FUNCTION);
                }
            }
        }
    }
    let effect = fn_has_external_effect(&meta, &words, &spans, &funcs, &is_local);
    if victory_blood::spirv_opt_v9::enabled() {
        thread_local! {
            static FWE_SC: std::cell::RefCell<(Vec<u8>, Vec<u32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        return FWE_SC.with(|cell| {
            let (flags, idx) = &mut *cell.borrow_mut();
            flags.clear();
            flags.extend(effect.iter().map(|&b| u8::from(b)));
            if idx.len() < meta.bound { idx.resize(meta.bound, 0); }
            victory_blood::spirv_opt_v9::u8_collect_nz(flags, idx)
                .map(|n| idx[..n].iter().copied().collect())
        });
    }
    Some((0..meta.bound as u32).filter(|&id| effect[id as usize]).collect())
}
