//! The cells structure views name. A slot stamped from a view of the top level
//! at a title address holds the device address of one 8-byte cell, the same
//! for the life of the process; the cell holds the device address of the host
//! structure built there now, or 0. The queue writes it in stream order right
//! after the build ([`victory_vulkan::accel::AccelCommand::Publish`]):
//!
//! - no slot is ever stamped again, and a slot copied anywhere (a root table, a
//!   ring of the title's) stays right for ever;
//! - a command before the write reads the old structure, which the replacing
//!   submission keeps until the card has passed it (`submit::finish`);
//! - a command after it reads the new one, built and visible by then.
//!
//! The cell memory is never freed, so a stale cell address is never a fault.
use super::storage::{Kind, Pool, Range};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use victory_vulkan::device::Device;

/// Top levels (distinct title addresses) that can be named; more read as none.
pub(crate) const CELLS: u32 = 8192;

/// Which cell each title address has. A cell is never given to another.
#[derive(Default)]
pub(super) struct Names(BTreeMap<u64, u32>);

impl Names {
    pub fn assign(&mut self, title: u64, cells: u32) -> Option<u32> {
        if let Some(&cell) = self.0.get(&title) {
            return Some(cell);
        }
        let next = u32::try_from(self.0.len()).ok().filter(|&n| n < cells)?;
        self.0.insert(title, next);
        Some(next)
    }
}

struct Table {
    range: Range,
    /// Holds the slab.
    _pool: Pool,
    names: Names,
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

/// A cell's buffer, byte offset in it and device address.
#[derive(Clone, Copy)]
pub(super) struct Cell {
    pub buffer: ash::vk::Buffer,
    pub offset: u64,
    pub address: u64,
}

/// The cell of the top level at `title`. `None` with every cell taken, or no
/// memory for the table.
pub(super) fn cell(d: &'static Device, title: u64) -> Option<Cell> {
    let mut slot = TABLE.lock();
    if slot.is_none() {
        let mut pool = Pool::default();
        let bytes = u64::from(CELLS) * 8;
        let mut range = pool.take(d, Kind::Cells, bytes, 16)?;
        range.write(&vec![0; bytes as usize])?;
        *slot = Some(Table { range, _pool: pool, names: Names::default() });
    }
    let table = slot.as_mut()?;
    let at = u64::from(table.names.assign(title, CELLS)?) * 8;
    Some(Cell {
        buffer: table.range.buffer(),
        offset: table.range.offset + at,
        address: table.range.address() + at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a slot holds for a title address never changes, whatever is built,
    /// destroyed or rebuilt there: so no slot and no copy of one can go stale.
    #[test]
    fn a_title_address_keeps_its_cell_and_no_other_gets_it() {
        let mut names = Names::default();
        let a = names.assign(0x200_0000_1000, 2);
        let b = names.assign(0x200_0000_2000, 2);
        assert_eq!((a, b), (Some(0), Some(1)));
        assert_eq!(names.assign(0x200_0000_1000, 2), a);
        assert_eq!(names.assign(0x200_0000_3000, 2), None, "a full table names nothing");
        assert_eq!(names.assign(0x200_0000_2000, 2), b);
    }
}
