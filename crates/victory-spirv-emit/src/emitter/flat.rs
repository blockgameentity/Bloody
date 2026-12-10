//! FLAT and GLOBAL memory: each lane loads or stores at its own address.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::{CODE, REGISTER};
use victory_spirv::builder::Builder;

use super::buffer_atomic::Rmw;
use super::names::{ReadValue, dwords};
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// The base and byte offset of a lane address a root parameter or registers hold.
    fn flat_at(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: victory_shader::resource::Address,
    ) -> Result<(victory_spirv::module::Id, victory_spirv::module::Id), Error> {
        Ok(match address.register {
            Some(register) => {
                let base = self.register_at(b, inst, register, address.offset)?;
                (base, b.constant_u32(0))
            }
            None if address.param == CODE => return Err(unsupported(inst)),
            None => (self.base_address(b, inst, address)?, self.byte_offset(b, address)?),
        })
    }

    /// A global (FLAT/GLOBAL) load or store, each lane at its own address:
    /// `global_load_dword*` and its stores.
    pub(super) fn flat(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Flat { dst, data, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        if let Some(rmw) = Rmw::of_flat(name) {
            // A read-modify-write at the lane's own address: through a root
            // parameter's or one the program computed in registers.
            let address = self.address(inst)?;
            let Some(Operand::Vector { reg: data_reg, .. }) = *data else {
                return Err(unsupported(inst));
            };
            let dst = match dst {
                Some(Operand::Vector { reg, .. }) => Some(*reg),
                _ => None,
            };
            let at = self.flat_at(b, inst, address)?;
            return self.buffer_atomic(b, inst, rmw, at, data_reg, dst);
        }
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
        if let Some(sub) = super::subdword::sub_kind(name) {
            if address.param == CODE && !storing && address.register.is_none() {
                let Some(Operand::Vector { reg, .. }) = *dst else {
                    return Err(unsupported(inst));
                };
                let offset = self.byte_offset(b, address)?;
                return self.sub_code_load(b, sub, offset, reg);
            }
            let at = self.flat_at(b, inst, address)?;
            let reg = match (storing, data, dst) {
                (true, Some(Operand::Vector { reg, .. }), _) => *reg,
                (false, _, Some(Operand::Vector { reg, .. })) => *reg,
                _ => return Err(unsupported(inst)),
            };
            return if storing {
                self.sub_store(b, inst, sub, at, reg)
            } else {
                self.sub_load(b, sub, at, reg)
            };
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
