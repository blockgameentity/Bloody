//! The strides a program declares for its structured views (`UsedResource`), in place of 4 bytes for every view: with 4,
//! the elements of neighbouring lanes overlap, and what overlapping stores leave is their order, which the ISA leaves
//! open. On where [`DECLARED`] is set or with `ARCHDIFF_STRIDES=1`; both sides (V# and stamp) get the same stride.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use victory_shader::native::{NativeProgram, RootType, UsedResource};

thread_local! {
    pub static DECLARED: Cell<bool> = const { Cell::new(false) };
    /// Descriptor address -> declared stride.
    static STRIDES: RefCell<BTreeMap<u64, u32>> = const { RefCell::new(BTreeMap::new()) };
}

/// Lays the strides of `program`'s tables over the `windows` of its setup, `(address, size, first layout index)`.
pub fn declare(program: &NativeProgram, windows: &[(u64, u64, u64)]) {
    let on = DECLARED.get() || std::env::var_os("ARCHDIFF_STRIDES").is_some();
    let window = |u: &UsedResource| {
        let n = program.layout.iter().position(|p| p.root == RootType::Table && (p.slot, p.user_data) == (u.slot, u.user_data))?;
        windows.iter().find(|w| w.2 == n as u64).map(|w| w.0)
    };
    let structured = |u: &&UsedResource| on && u.root == RootType::Table && u.dwords == 4 && u.stride > 4 && u.stride % 4 == 0 && u.stride < 1 << 14;
    let of = |u: &UsedResource| Some((window(u)? + 4 * u64::from(u.table_offset_dwords), u.stride));
    let strides = program.used.iter().filter(structured).filter_map(of).collect();
    STRIDES.with(|s| *s.borrow_mut() = strides);
}

/// With [`DECLARED`]: whether `word0` of a V# is no descriptor of a table window (a descriptor index past the table reads
/// data). The translation finds no stamp there and answers as for a null view.
pub(super) fn no_view(word0: u32, word1: u32) -> bool {
    let root_desc = (0x20..0x40).contains(&(word1 & 0xffff)) && (word0 & 0x0fff_ffff) == 0;
    DECLARED.get() && word0 != super::fake::MAGIC && !root_desc
}

/// The stride declared for the view whose descriptor is at `descriptor`.
pub(super) fn of(descriptor: u64) -> Option<u32> {
    STRIDES.with(|s| s.borrow().get(&descriptor).copied())
}

#[test]
fn both_sides_read_the_declared_stride() {
    use super::fake::{Mem, Side};
    use victory_shader::native::ResourceType;
    let mut p = super::tests_writelane::program(&[]);
    let (user_data, slot) = (p.layout[0].user_data, p.layout[0].slot);
    p.used = vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 36, dwords: 4, user_data, slot }];
    let windows = vec![(0x1000_0000, super::fake::WINDOW, 0)];
    let read = || {
        let mem = |side| Mem::new(7, side, windows.clone());
        (mem(Side::Native).read(0x1000_0024, 4) >> 16, mem(Side::Stamped).read(0x1000_0038, 4))
    };
    declare(&p, &windows);
    assert_eq!(read(), (4, 4));
    DECLARED.set(true);
    declare(&p, &windows);
    assert_eq!(read(), (36, 36));
}
