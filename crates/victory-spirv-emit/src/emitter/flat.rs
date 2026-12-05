//! FLAT and GLOBAL memory: each lane loads or stores at its own address.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::{CODE, REGISTER};
use victory_spirv::builder::Builder;

use super::names::{ReadValue, dwords};
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// A global (FLAT/GLOBAL) load or store, each lane at its own address:
    /// `global_load_dword*` and its stores.
    pub(super) fn flat(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Flat { dst, data, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let storing = name.starts_with("global_store_") || name.starts_with("flat_store_");
        let n = dwords(name).ok_or_else(|| unsupported(inst))?;
        let address = self.address(inst)?;
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let at = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if at <= 8 {
                tracing::warn!(
                    name,
                    at = format_args!("{:#x}", inst.machine.offset),
                    param = address.param,
                    offset = format_args!("{:#x}", address.offset),
                    dynamic = address.dynamic.is_some(),
                    "a buffer access's base"
                );
            }
        }
        // An address the program computed in registers (the title's raw
        // title address): the 64-bit value comes from those registers and is
        // dereferenced through the same guard a root parameter's is.
        if address.param == REGISTER {
            if storing {
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err(unsupported(inst));
                };
                let mut vals = Vec::with_capacity(usize::from(n));
                for k in 0..n {
                    let value =
                        self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
                    let Some(value) = value else {
                        return Err(unsupported(inst));
                    };
                    vals.push(b.bitcast(self.types.u32_, value));
                }
                return self.register_store(b, inst, address, &vals);
            }
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            return self.register_load(b, inst, address, n, |k| Reg::V(reg.wrapping_add(k)));
        }
        let offset = self.byte_offset(b, address)?;
        if address.param == CODE {
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            if storing {
                return Err(Error::Unsupported {
                    offset: inst.machine.offset,
                    what: "a store into the program's own code",
                });
            }
            return self.code_read(b, offset, n, |k| Reg::V(reg.wrapping_add(k)));
        }
        if storing {
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err(unsupported(inst));
            };
            let mut vals = Vec::with_capacity(usize::from(n));
            for k in 0..n {
                let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
                let Some(value) = value else {
                    return Err(unsupported(inst));
                };
                vals.push(b.bitcast(self.types.u32_, value));
            }
            self.guarded_store(b, inst, address, offset, &vals)
        } else {
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            self.guarded_load(b, inst, address, offset, n, |k| Reg::V(reg.wrapping_add(k)))
        }
    }
}
