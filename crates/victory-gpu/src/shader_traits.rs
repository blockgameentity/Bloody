//! What a translated module does that can keep a GPU busy: loops and the
//! per-lane state machine, read from its SPIR-V. A hang report
//! (`record::hang`) names these beside each pipeline of the stuck submission.
//!
//! Read from the module rather than carried from the translator because the
//! shader cache hands back SPIR-V only (a cached translation has lost its
//! `machine` flag).

use std::collections::HashMap;
use std::sync::OnceLock;

use parking_lot::Mutex;

/// `OpLoopMerge`, `OpSwitch`, `OpBranch`, `OpLabel`: the opcodes the scan reads.
const OP_LOOP_MERGE: u32 = 246;
const OP_SWITCH: u32 = 251;
const OP_BRANCH: u32 = 249;
const OP_LABEL: u32 = 248;

/// Loops and shape of one translated module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Traits {
    /// `OpLoopMerge` count: one per structured loop (the state machine has one).
    pub(crate) loops: u32,
    /// The module is the state machine: one loop whose header branches to a
    /// block ending in an `OpSwitch` (see `victory-spirv-emit`'s `machine`).
    pub(crate) machine: bool,
}

/// Reads `spirv` (little-endian words). An unreadable module is all zeros.
pub(crate) fn scan(spirv: &[u8]) -> Traits {
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut traits = Traits::default();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return traits;
    }
    // Per block: its terminator (`OpSwitch`?) and where it branches.
    let mut label = 0u32;
    let mut switch_blocks: Vec<u32> = Vec::new();
    let mut header_targets: Vec<u32> = Vec::new();
    let mut header_of: Option<u32> = None;
    let mut branch_of: HashMap<u32, u32> = HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let op = words[at] & 0xffff;
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            break;
        }
        match op {
            OP_LABEL => label = words[at + 1],
            OP_LOOP_MERGE => {
                traits.loops += 1;
                header_of = Some(label);
            }
            OP_BRANCH => {
                branch_of.insert(label, words[at + 1]);
            }
            OP_SWITCH => switch_blocks.push(label),
            _ => {}
        }
        at += len;
    }
    if let Some(header) = header_of {
        header_targets.extend(branch_of.get(&header).copied());
    }
    // Only a lone loop whose header falls into a switch is the machine: a
    // structured shader may switch inside a loop, and has more loops anyway.
    traits.machine = traits.loops == 1 && header_targets.iter().any(|t| switch_blocks.contains(t));
    traits
}

static TRAITS: OnceLock<Mutex<HashMap<String, Traits>>> = OnceLock::new();

/// Records the traits of shader `hash` from its module, once per hash.
pub(crate) fn note(hash: &str, spirv: &[u8]) {
    let map = TRAITS.get_or_init(|| Mutex::new(HashMap::new()));
    if map.lock().contains_key(hash) {
        return;
    }
    let traits = scan(spirv);
    map.lock().insert(hash.to_owned(), traits);
}

/// The traits noted for shader `hash`.
pub(crate) fn of(hash: &str) -> Option<Traits> {
    TRAITS.get()?.lock().get(hash).copied()
}

/// The stage hashes named in a pipeline label (`vertex:h(name)+pixel:h`).
pub(crate) fn hashes_in_label(label: &str) -> impl Iterator<Item = &str> {
    label.split('+').filter_map(|part| {
        let (_, rest) = part.split_once(':')?;
        let hash = rest.split('(').next()?;
        (!hash.is_empty()).then_some(hash)
    })
}

/// Combined traits of a pipeline label's shaders: loops summed, machine if any.
pub(crate) fn of_label(label: &str) -> Traits {
    hashes_in_label(label).filter_map(of).fold(Traits::default(), |a, t| Traits {
        loops: a.loops + t.loops,
        machine: a.machine || t.machine,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(insts: &[&[u32]]) -> Vec<u8> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        for i in insts {
            w.push(((i.len() as u32) << 16) | i[0]);
            w.extend_from_slice(&i[1..]);
        }
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn counts_a_structured_loop_and_no_machine() {
        let _serial = crate::test_serial::lock();
        let m = module(&[
            &[OP_LABEL, 1],
            &[OP_BRANCH, 2],
            &[OP_LABEL, 2],
            &[OP_LOOP_MERGE, 4, 3, 0],
            &[OP_BRANCH, 5],
            &[OP_LABEL, 5],
            &[OP_BRANCH, 3],
        ]);
        assert_eq!(scan(&m), Traits { loops: 1, machine: false });
    }

    #[test]
    fn a_loop_header_falling_into_a_switch_is_the_machine() {
        let _serial = crate::test_serial::lock();
        let m = module(&[
            &[OP_LABEL, 1],
            &[OP_BRANCH, 2],
            &[OP_LABEL, 2],
            &[OP_LOOP_MERGE, 4, 3, 0],
            &[OP_BRANCH, 5],
            &[OP_LABEL, 5],
            &[OP_SWITCH, 9, 4, 0, 6],
        ]);
        assert_eq!(scan(&m), Traits { loops: 1, machine: true });
    }

    #[test]
    fn garbage_is_all_zero_and_labels_name_their_hashes() {
        let _serial = crate::test_serial::lock();
        assert_eq!(scan(&[1, 2, 3]), Traits::default());
        let hashes: Vec<_> = hashes_in_label("mesh:ab12(MS_x)+pixel:cd34").collect();
        assert_eq!(hashes, ["ab12", "cd34"]);
    }
}
