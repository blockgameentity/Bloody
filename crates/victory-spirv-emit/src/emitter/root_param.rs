//! A root parameter's value as the shader reads it out of the parameter block
//! (split out of `memory.rs`).

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

impl Emitter<'_> {
    /// The parameter-block slot (`u64` index) holding root parameter `param`'s value.
    pub(super) fn parameter_slot(&self, param: usize) -> Result<u32, Error> {
        Ok(match self.program.layout.get(param) {
            // The heap has no root-signature slot: its base has one of its own.
            Some(entry) if entry.root == victory_shader::RootType::ResourceHeap => victory_shader::emit::RESOURCE_HEAP_SLOT,
            // Nor has the sampler heap: its layout slot (0) is the title's first table.
            Some(entry) if entry.root == victory_shader::RootType::SamplerHeap && victory_shader::emit::sampler_heap() => {
                self.sampler_heap_slot()?
            }
            Some(entry) => u32::from(entry.slot),
            None => u32::try_from(param)
                .map_err(|_| Error::Unsupported { offset: 0, what: "a root parameter beyond the parameter block" })?,
        })
    }

    /// The sampler heap's block slot, refused where the title's own root argument occupies it.
    fn sampler_heap_slot(&self) -> Result<u32, Error> {
        use victory_shader::RootType;
        let slot = victory_shader::emit::SAMPLER_HEAP_SLOT;
        let taken = self.program.layout.iter().any(|p| {
            u32::from(p.slot) == slot
                && !matches!(p.root, RootType::ResourceHeap | RootType::SamplerHeap | RootType::ImmediateSampler)
        });
        if taken {
            return Err(Error::Unsupported { offset: 0, what: "a root argument in the sampler heap's block slot" });
        }
        Ok(slot)
    }

    /// The 64-bit device address that holds root parameter `param`'s value.
    pub(super) fn parameter_value(&mut self, b: &mut Builder, param: usize) -> Result<Id, Error> {
        let Some(block) = self.parameters else {
            return Err(Error::Unsupported {
                offset: 0,
                what: "a root parameter with no parameter block",
            });
        };
        // `param` is an index into `program.layout`, whose entries are root
        // parameter / table ranges; `entry.slot` is the D3D12 root-signature
        // slot index that `SetGraphicsRoot*` writes into the block. Indexing
        // by `param` instead of `entry.slot` read unset slots (e.g. 22) as 0.
        let layout_entry = self.program.layout.get(param);
        let slot = self.parameter_slot(param)?;
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if let Some(entry) = layout_entry
                && usize::from(entry.slot) != param
                && SAID.fetch_add(1, Ordering::Relaxed) < 8
            {
                tracing::info!(
                    param,
                    slot = entry.slot,
                    root = ?entry.root,
                    table_offset_dwords = entry.table_offset_dwords,
                    "mapped layout param index to root signature slot"
                );
            }
        }
        // A *table* read as a buffer base is a mismatch worth naming.
        //
        // `block[slot]` holds the table's base address; the descriptor a
        // buffer load wants is at `table + offset`, inside it. So a program
        // that says `root=Table` here and then does a `buffer_load` off the
        // value reads the table's own bytes as data, which is a plausible
        // shape of garbage and not a crash -- exactly the kind of wrong that
        // survives to a black frame. Printed once per (param, slot), because
        // the fix is at the layout, not per instruction.
        //
        // The value is *right* when `resolve_table_address` finds the view tag
        // in the slot it names (`s[code] == VIEW_TAG`), which is why this is a
        // warning and not a refusal: the emitter's own null-and-tag guarded
        // indirection is what makes a table a legitimate base here.
        if let Some(entry) = layout_entry
            && entry.root == victory_shader::RootType::Table
        {
            use std::collections::HashSet;
            use std::sync::OnceLock;
            static SAID: OnceLock<std::sync::Mutex<HashSet<(usize, u32)>>> = OnceLock::new();
            let seen = SAID.get_or_init(|| std::sync::Mutex::new(HashSet::new()));
            let first = seen
                .lock()
                .map(|mut seen| seen.insert((param, slot)))
                .unwrap_or(false);
            if first {
                tracing::warn!(
                    param,
                    slot,
                    table_offset_dwords = entry.table_offset_dwords,
                    "a descriptor table is a buffer base here: the slot's stamped \
                     device address is used when it carries the view tag, and the \
                     table's own bytes otherwise"
                );
            }
        }
        let cur_block = b.current_label();
        if let Some(cached) = self.addr_cache.get_param(cur_block, slot) {
            return Ok(cached);
        }
        // `block` is `struct { u64[] }`, so the chain is member 0, then the
        // element.
        let index = b.constant_u32(slot);
        // The block holds one 64-bit device address per root parameter, which
        // is what `OpConvertUToPtr` takes under the physical addressing model
        // this module declares.
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let at = b.access_chain(ptr_ty, array, &[index]);
        let value = b.load(u64_, at);
        // In the *shader*, this is the descriptor an `s_buffer_load` reads: a
        // device address the Vulkan side publishes into the block. A zero here
        // is a read of nothing, which is a black frame with no validation error
        // to say so -- so the value is named, and a disassembly of the module
        // (`spirv-dis` names OpName) can point at it.
        b.name(value, "root_parameter");
        self.addr_cache.put_param(cur_block, slot, value);
        Ok(value)
    }
}
