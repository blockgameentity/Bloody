//! Per-SPIR-V-block cache of root-parameter loads and resolved table
//! addresses/strides (split out of `memory_guard`).

use victory_shader::resource::Address;
use victory_spirv::Id;

/// Per-SPIR-V-block cache of read-only root parameter loads and resolved
/// descriptor-table addresses/strides. Cleared automatically whenever
/// `Builder::current_label()` changes so every cached `Id` strictly dominates
/// its reuse in the same SPIR-V basic block.
#[derive(Clone, Debug, Default)]
pub(crate) struct BlockAddrCache {
    block: Option<Id>,
    params: Vec<(u32, Id)>,
    table_loads: Vec<(Address, Id)>,
    table_strides: Vec<((Address, Id), Id)>,
}

impl BlockAddrCache {
    fn sync(&mut self, block: Option<Id>) {
        if self.block != block || block.is_none() {
            self.block = block;
            self.params.clear();
            self.table_loads.clear();
            self.table_strides.clear();
        }
    }

    pub(crate) fn get_param(&mut self, block: Option<Id>, slot: u32) -> Option<Id> {
        self.sync(block);
        self.params.iter().find(|&&(s, _)| s == slot).map(|&(_, id)| id)
    }

    pub(crate) fn put_param(&mut self, block: Option<Id>, slot: u32, id: Id) {
        self.sync(block);
        if block.is_some() {
            self.params.push((slot, id));
        }
    }

    pub(crate) fn get_table_load(&mut self, block: Option<Id>, addr: Address) -> Option<Id> {
        self.sync(block);
        self.table_loads.iter().find(|&&(a, _)| a == addr).map(|&(_, id)| id)
    }

    pub(crate) fn put_table_load(&mut self, block: Option<Id>, addr: Address, id: Id) {
        self.sync(block);
        if block.is_some() {
            self.table_loads.push((addr, id));
        }
    }

    pub(crate) fn get_table_stride(&mut self, block: Option<Id>, addr: Address, default_stride: Id) -> Option<Id> {
        self.sync(block);
        self.table_strides
            .iter()
            .find(|&&((a, d), _)| a == addr && d == default_stride)
            .map(|&(_, id)| id)
    }

    pub(crate) fn put_table_stride(&mut self, block: Option<Id>, addr: Address, default_stride: Id, id: Id) {
        self.sync(block);
        if block.is_some() {
            self.table_strides.push(((addr, default_stride), id));
        }
    }
}
