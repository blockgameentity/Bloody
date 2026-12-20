//! G21's CPU half: which root slots a translated module reads and at which table offsets, found in its SPIR-V
//! (`resolve_table_view_root(slot, off, ..)`, `resolve_table_bounds_root(slot, off, ..)`, `ptr_check_root_reach(slot)`),
//! so the gate can bind a table of view records for every table slot and a buffer for every direct root slot
//! without the kernel's frame dump. Nothing here needs a device.

use std::collections::{BTreeMap, BTreeSet};

/// What the module does with one root parameter slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RootUse {
    /// Byte offsets of the 32-byte view records read through the slot as a table.
    pub offs: BTreeSet<u32>,
    /// Whether the slot is read as a table at all (else only as a direct base: `ptr_check_root_reach` alone).
    pub table: bool,
}

/// Root slots used by the entry's calls of the resolve helpers; only calls with constant operands count.
pub(super) fn root_uses(module: &[u8]) -> BTreeMap<u32, RootUse> {
    let w: Vec<u32> = module.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (mut names, mut consts) = (BTreeMap::<u32, String>::new(), BTreeMap::<u32, u32>::new());
    let mut calls: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut at = 5;
    while at < w.len() {
        let (op, count) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        if count == 0 || at + count > w.len() {
            break;
        }
        let args = &w[at + 1..at + count];
        match op {
            5 if args.len() >= 2 => {
                let bytes: Vec<u8> = args[1..].iter().flat_map(|x| x.to_le_bytes()).take_while(|&b| b != 0).collect();
                names.insert(args[0], String::from_utf8_lossy(&bytes).into_owned());
            }
            43 if args.len() == 3 => {
                consts.insert(args[1], args[2]);
            }
            57 if args.len() >= 3 => calls.push((args[2], args[3..].to_vec())),
            _ => {}
        }
        at += count;
    }
    let mut out: BTreeMap<u32, RootUse> = BTreeMap::new();
    for (callee, args) in calls {
        let Some(name) = names.get(&callee) else { continue };
        let value = |i: usize| args.get(i).and_then(|id| consts.get(id)).copied();
        if name.starts_with("resolve_table_view_root") || name.starts_with("resolve_table_bounds_root") {
            if let (Some(slot), Some(off)) = (value(0), value(1)) {
                let u = out.entry(slot).or_default();
                u.table = true;
                u.offs.insert(off);
            }
        } else if name.starts_with("ptr_check_root_reach") && let Some(slot) = value(0) {
            out.entry(slot).or_default();
        }
    }
    out
}

/// The view records to write: `(root slot, descriptor index)` for every table slot and offset.
pub(super) fn records(uses: &BTreeMap<u32, RootUse>) -> Vec<(u32, u32)> {
    uses.iter().filter(|(_, u)| u.table).flat_map(|(&s, u)| u.offs.iter().map(move |&o| (s, o / 32))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ins(op: u32, args: &[u32]) -> Vec<u32> {
        let mut v = vec![((args.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(args);
        v
    }

    fn name(id: u32, s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        let mut args = vec![id];
        args.extend(bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
        ins(5, &args)
    }

    fn module(body: Vec<Vec<u32>>) -> Vec<u8> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        w.extend(body.into_iter().flatten());
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn the_slots_offsets_and_direct_bases_of_the_helper_calls_are_found() {
        let m = module(vec![
            name(10, "resolve_table_view_root"),
            name(11, "resolve_table_bounds_root"),
            name(12, "ptr_check_root_reach"),
            ins(21, &[2, 32, 0]),
            ins(43, &[2, 20, 3]),
            ins(43, &[2, 21, 64]),
            ins(43, &[2, 22, 96]),
            ins(43, &[2, 23, 7]),
            ins(57, &[2, 30, 10, 20, 21, 5, 6]),
            ins(57, &[2, 31, 11, 20, 22, 5]),
            ins(57, &[2, 32, 12, 23]),
            ins(57, &[2, 33, 10, 99, 21, 5, 6]),
        ]);
        let u = root_uses(&m);
        assert_eq!(u.keys().copied().collect::<Vec<_>>(), [3, 7], "a call with a non-constant slot is not counted");
        assert_eq!((u[&3].table, u[&3].offs.iter().copied().collect::<Vec<_>>()), (true, vec![64, 96]));
        assert_eq!((u[&7].table, u[&7].offs.len()), (false, 0), "a slot read only through its reach is a direct base");
        assert_eq!(records(&u), [(3, 2), (3, 3)]);
    }

    #[test]
    fn a_module_without_names_or_calls_uses_no_root() {
        assert!(root_uses(&module(vec![ins(21, &[2, 32, 0])])).is_empty());
        assert!(root_uses(&[1, 2, 3]).is_empty());
    }
}
