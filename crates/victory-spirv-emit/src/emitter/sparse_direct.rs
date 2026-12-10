//! `VICTORY_SPARSE_DIRECT`: no range scan, the address is folded into the
//! sparse window instead (design: `docs/design/sparsewin.md`).
//!
//! The host binds every page a shader may reach into one sparse buffer
//! (`victory_vulkan::sparse_window`, gate G7), so a device address is
//! `base + (title address - origin)`. With `residencyNonResidentStrict` an
//! unbound page reads 0 and swallows writes: the console's rule, enforced by
//! the hardware. What the hardware cannot do is accept an address *outside*
//! the buffer, so the one thing left for the shader is to make every address
//! land inside it:
//!
//! ```text
//! folded = K + ((address - K) & (2^39 - 1))        K = the window's base
//! ```
//!
//! Two ALU ops, no table. An in-window address is its own fold; any other
//! value (a title word used as a pointer, garbage) lands on some page of the
//! window, which is unbound unless the title really has memory there (reads 0
//! or someone's data, never a fault). The offset a caller adds afterwards
//! (< 4 GiB plus the access width) stays inside the buffer's never-bound pad
//! (`victory_shader::emit::SPARSE_PAD_BYTES`). `K` comes from the guard header
//! (+16, one more load) or, with `VICTORY_SPARSE_DIRECT=0x<hex>`, is a
//! constant of the module (the host must then place the buffer there with an
//! opaque capture address).
//!
//! Needs the pointer guard's header (`VICTORY_PTR_CHECK`, default on): the
//! `live` test (>= 64 KiB, the null rule) stays, the table scan goes and the
//! helpers become `Inline`.

use victory_shader::emit::{SPARSE_HEADER_BASE_AT, SPARSE_WINDOW_BYTES};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::ptr_check::PtrCheck;

/// Where the window's base comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Base {
    /// One `u64` in the guard header, written by the host.
    Header,
    /// A constant of the module.
    Fixed(u64),
}

/// Parses the switch value: `1` = [`Base::Header`], `0x<hex>` = [`Base::Fixed`],
/// anything else (unset, empty, `0`) = off.
pub(crate) fn parse(value: Option<&str>) -> Option<Base> {
    let v = value?.trim();
    if v == "1" {
        return Some(Base::Header);
    }
    let k = u64::from_str_radix(v.strip_prefix("0x")?, 16).ok()?;
    (k != 0).then_some(Base::Fixed(k))
}

/// The mode the environment asks for (`VICTORY_SPARSE_DIRECT`).
pub(crate) fn mode() -> Option<Base> {
    parse(std::env::var("VICTORY_SPARSE_DIRECT").ok().as_deref())
}

impl<'a> Emitter<'a> {
    /// Whether `VICTORY_SPARSE_DIRECT` is on and the guard header exists.
    pub(crate) fn sparse_direct(&self) -> bool {
        self.ptr_check.is_some() && mode().is_some()
    }

    /// `convert_u_to_ptr` of `address`, folded into the window when
    /// [`Self::sparse_direct`]; the plain conversion otherwise.
    pub(crate) fn direct_ptr(&mut self, b: &mut Builder, ptr_ty: Id, address: Id) -> Id {
        let address = self.fold_into_window(b, address);
        b.convert_u_to_ptr(ptr_ty, address)
    }

    /// `K + ((address - K) & mask)`, or `address` itself when the mode is off.
    pub(crate) fn fold_into_window(&mut self, b: &mut Builder, address: Id) -> Id {
        let (Some(mode), Some(check)) = (mode(), self.ptr_check) else {
            return address;
        };
        let u64_ = b.int(64, false);
        let k = match mode {
            Base::Fixed(k) => b.constant_u64(k),
            Base::Header => self.window_base(b, check),
        };
        let mask = b.constant_u64(SPARSE_WINDOW_BYTES - 1);
        let rel = b.isub(u64_, address, k);
        let rel = b.bitwise_and(u64_, rel, mask);
        b.iadd(u64_, k, rel)
    }

    /// The window base from the guard header (`+16`).
    fn window_base(&mut self, b: &mut Builder, check: PtrCheck) -> Id {
        let table = self.table_address(b, check);
        let array = self.physical_array(b);
        let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let header = b.convert_u_to_ptr(dwords_ptr, table);
        let at = b.constant_u32(SPARSE_HEADER_BASE_AT);
        self.word_at(b, header, at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_value_is_parsed() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("1")), Some(Base::Header));
        assert_eq!(parse(Some("0x8000000000")), Some(Base::Fixed(0x80_0000_0000)));
        assert_eq!(parse(Some("0x0")), None);
        assert_eq!(parse(Some("yes")), None);
    }
}
