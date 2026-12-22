//! The listed view is the structure the walk traverses: each listed load of the root pointer
//! takes its address from that view's words and from no other load's.

use std::collections::{HashMap, HashSet};

use crate::ir::{Inst, Program, Reg, Value};

/// `Err` where a root load at one of `roots` is not addressed by the view load at `view`.
pub(super) fn check(p: &Program, view: usize, roots: &[usize]) -> Result<(), String> {
    let mut defs: HashMap<Value, &Inst> = HashMap::new();
    let mut phis: HashMap<Value, &[Value]> = HashMap::new();
    for block in &p.blocks {
        phis.extend(block.phis.iter().map(|f| (f.value, f.args.as_slice())));
        for inst in &block.insts {
            defs.extend(inst.writes.iter().map(|w| (w.1, inst)));
        }
    }
    for &root in roots {
        let load = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.machine.offset == root)
            .ok_or_else(|| format!("no instruction at the root load {root:#x}"))?;
        let mut work: Vec<Value> = operands(load);
        let mut seen = HashSet::new();
        let mut from_view = false;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(args) = phis.get(&v) {
                work.extend_from_slice(args);
            }
            let Some(def) = defs.get(&v) else { continue };
            if def.machine.offset == view {
                from_view = true;
            } else if def.name().contains("load") {
                return Err(format!(
                    "the root load at {root:#x} is addressed by the load at {:#x}, not only by the view at {view:#x}",
                    def.machine.offset
                ));
            } else {
                work.extend(operands(def));
            }
        }
        if !from_view {
            return Err(format!("the root load at {root:#x} is not addressed by the view at {view:#x}"));
        }
    }
    Ok(())
}

/// The values of `inst`'s own operands, without masks and flags it only chooses by.
fn operands(inst: &Inst) -> Vec<Value> {
    let own = &inst.reads[..inst.src_reads];
    // `v_cndmask_b32 d, a, b, mask`: the address is `a` or `b`.
    let own = match inst.name() {
        "v_cndmask_b32" => &own[..own.len().min(2)],
        // `v_readlane_b32 d, v, lane`: a lane of `v`, whichever it is.
        "v_readlane_b32" => &own[..own.len().min(1)],
        _ => own,
    };
    own.iter().filter(|r| !matches!(r.0, Reg::Scc)).map(|r| r.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    fn tied(view: usize) -> Result<(), String> {
        let words: [u32; 7] = [
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xF408_0200, 0xFA00_0010, // s_load_dwordx4 s[8:11], s[0:1], 16
            0xF404_0302, 0xFA00_0030, // s_load_dwordx2 s[12:13], s[4:5], 48
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        check(&ir::build(&code, false, 256).expect("builds"), view, &[0x10])
    }

    #[test]
    fn a_root_loaded_through_the_view_is_tied_to_it() {
        tied(0).unwrap();
    }

    /// The lane a root pointer is read back from may depend on anything.
    #[test]
    fn the_lane_read_is_not_part_of_the_address() {
        let words: [u32; 10] = [
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xF400_0500, 0xFA00_0020, // s_load_dword s20, s[0:1], 32
            0x7E00_0204, // v_mov_b32 v0, s4
            0xD760_000C, 0x0000_2900, // v_readlane_b32 s12, v0, s20
            0xF404_0386, 0xFA00_0030, // s_load_dwordx2 s[14:15], s[12:13], 48
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 256).expect("builds");
        check(&p, 0, &[0x1c]).unwrap();
        assert!(check(&p, 8, &[0x1c]).is_err());
    }

    #[test]
    fn a_root_loaded_through_another_view_is_refused() {
        assert!(tied(8).is_err());
    }
}
