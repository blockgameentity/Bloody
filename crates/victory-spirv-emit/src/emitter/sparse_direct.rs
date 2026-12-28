//! `VICTORY_SPARSE_DIRECT`: no range scan; the address is brought into the
//! sparse window instead (design: `docs/design/sparsewin.md`).
//!
//! The host binds every page a shader may reach into one sparse buffer
//! (`victory_vulkan::sparse_window`, gate G7), so a device address is
//! `K + (title address - origin)`. With `residencyNonResidentStrict` an
//! unbound page reads 0 and swallows writes: the console's rule, enforced by
//! the hardware. The hardware cannot take an address *outside* the buffer, so
//! the shader makes every address land inside it. **Default (select form):**
//!
//! ```text
//! a' = (a - K) < 2^39 ? a : K + 2^39              K = the window's base
//! ```
//!
//! sub, compare, select. An out-of-window address (the world makes millions of
//! them) goes to the never-bound pad: reads 0, writes dropped, exactly what the
//! guard does, and it can never land on a bound page, so a wild store cannot
//! corrupt live title data. The offset a caller adds afterwards (< 4 GiB plus
//! the access width) stays inside the pad (`SPARSE_PAD_BYTES`).
//! `VICTORY_SPARSE_DIRECT=fold` is the pure fold `K + ((a - K) & (2^39 - 1))`
//! (one op cheaper, but a wild store aliases onto a bound page: diagnostic only).
//! `K` comes from the guard header (+24, one more load) or, with
//! `VICTORY_SPARSE_DIRECT=0x<hex>`, is a constant of the module (the host must
//! then place the buffer there with an opaque capture address).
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

/// How an address is brought into the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// `off = a - K; a' = off < 2^39 ? a : K + 2^39`: anything outside the window
    /// goes to the never-bound pad (reads 0, writes dropped, as the guard does).
    Select,
    /// `K + ((a - K) & mask)`: wild addresses alias onto window pages (a wild
    /// store can corrupt live title data). Diagnostic only.
    Fold,
}

/// Where the window's base comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Base {
    /// One `u64` in the guard header, written by the host.
    Header,
    /// A constant of the module.
    Fixed(u64),
}

/// The parsed switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mode {
    pub base: Base,
    pub form: Form,
}

/// Parses the switch value: `1` = select form, base from the header;
/// `fold` = fold form (diagnostic); `0x<hex>` = select form, constant base;
/// `fold:0x<hex>` = both. Anything else (unset, empty, `0`) = off.
pub(crate) fn parse(value: Option<&str>) -> Option<Mode> {
    let v = value?.trim();
    let (form, rest) = match v.strip_prefix("fold") {
        Some(r) => (Form::Fold, r.strip_prefix(':').unwrap_or(r)),
        None => (Form::Select, v),
    };
    if rest.is_empty() && form == Form::Fold || rest == "1" {
        return Some(Mode { base: Base::Header, form });
    }
    let k = u64::from_str_radix(rest.strip_prefix("0x")?, 16).ok()?;
    (k != 0).then_some(Mode { base: Base::Fixed(k), form })
}

/// The mode the environment asks for (`VICTORY_SPARSE_DIRECT`).
pub(crate) fn mode() -> Option<Mode> {
    parse(std::env::var("VICTORY_SPARSE_DIRECT").ok().as_deref())
}

/// The address a shader dereferences, as a function of the window (pure
/// model of what the emitter spells; `k` = the window base).
#[allow(dead_code)] pub(crate) fn model(form: Form, a: u64, k: u64) -> u64 {
    let off = a.wrapping_sub(k);
    match form {
        Form::Fold => k.wrapping_add(off & (SPARSE_WINDOW_BYTES - 1)),
        Form::Select if off < SPARSE_WINDOW_BYTES => a,
        Form::Select => k.wrapping_add(SPARSE_WINDOW_BYTES),
    }
}

impl<'a> Emitter<'a> {
    /// Whether `VICTORY_SPARSE_DIRECT` is on and the guard header exists.
    pub(crate) fn sparse_direct(&self) -> bool {
        self.ptr_check.is_some() && mode().is_some()
    }

    /// `convert_u_to_ptr` of `address` brought into the window when
    /// [`Self::sparse_direct`]; the plain conversion otherwise.
    pub(crate) fn direct_ptr(&mut self, b: &mut Builder, ptr_ty: Id, address: Id) -> Id {
        let address = self.fold_into_window(b, address);
        b.convert_u_to_ptr(ptr_ty, address)
    }

    /// The window address of `address` (the [`model`] of the mode), or
    /// `address` itself when the mode is off.
    pub(crate) fn fold_into_window(&mut self, b: &mut Builder, address: Id) -> Id {
        let (Some(mode), Some(check)) = (mode(), self.ptr_check) else {
            return address;
        };
        let u64_ = b.int(64, false);
        let (k, cached_pad) = match mode.base {
            Base::Fixed(k) => (b.constant_u64(k), None),
            Base::Header => (self.window_base(b, check), self.sparse_pad_ssa),
        };
        let rel = b.isub(u64_, address, k);
        match mode.form {
            Form::Fold => {
                let mask = b.constant_u64(SPARSE_WINDOW_BYTES - 1);
                let rel = b.bitwise_and(u64_, rel, mask);
                b.iadd(u64_, k, rel)
            }
            Form::Select => {
                let size = b.constant_u64(SPARSE_WINDOW_BYTES);
                let inside = b.ult(self.types.bool_, rel, size);
                let pad = cached_pad.unwrap_or_else(|| match mode.base {
                    Base::Fixed(c) => b.constant_u64(c.wrapping_add(SPARSE_WINDOW_BYTES)),
                    Base::Header => b.iadd(u64_, k, size),
                });
                b.select(u64_, inside, address, pad)
            }
        }
    }

    /// Declares the `Private` copy of the window base header word (`+24`) when reading it from the header.
    pub(crate) fn declare_sparse_base(&mut self, module: &mut crate::module::Module) {
        if !self.sparse_direct() || self.parameters.is_none() {
            return;
        }
        if !matches!(mode(), Some(Mode { base: Base::Header, .. })) {
            return;
        }
        let b = module.builder();
        let u64_ = b.int(64, false);
        let zero = b.constant_u64(0);
        let id = b.variable(u64_, StorageClass::Private, Some(zero));
        module.include_global(id);
        self.sparse_base = Some(id);
    }

    /// `main`'s entry block: reads the window base (`+24`) from the guard header once.
    pub(crate) fn init_sparse_base(&mut self, b: &mut Builder) {
        let Some(var) = self.sparse_base else { return };
        let u64_ = b.int(64, false);
        let bool_ = self.types.bool_;
        let zero64 = b.constant_u64(0);
        let table = self.table_address(b, PtrCheck);
        let has = b.inotequal(bool_, table, zero64);
        let before_block = b.at(b.current_label().expect("init_sparse_base in entry block"));
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(has, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let header = b.convert_u_to_ptr(ptr, table);
        let at = b.constant_u32(SPARSE_HEADER_BASE_AT);
        let word = self.word_at(b, header, at);
        b.store(var, word);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let val = b.phi(u64_, &[(word, then_block), (zero64, before_block)]);
        self.sparse_base_ssa = Some(val);
        if matches!(mode(), Some(Mode { form: Form::Select, .. })) {
            let size = b.constant_u64(SPARSE_WINDOW_BYTES);
            self.sparse_pad_ssa = Some(b.iadd(u64_, val, size));
        }
    }

    /// The window base from the guard header (`+24`).
    fn window_base(&mut self, b: &mut Builder, check: PtrCheck) -> Id {
        if let Some(val) = self.sparse_base_ssa {
            return val;
        }
        if let Some(var) = self.sparse_base {
            let u64_ = b.int(64, false);
            return b.load(u64_, var);
        }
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

    fn m(base: Base, form: Form) -> Option<Mode> {
        Some(Mode { base, form })
    }

    #[test]
    fn the_switch_value_is_parsed() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("1")), m(Base::Header, Form::Select));
        assert_eq!(parse(Some("fold")), m(Base::Header, Form::Fold));
        assert_eq!(parse(Some("0x8000000000")), m(Base::Fixed(0x80_0000_0000), Form::Select));
        assert_eq!(parse(Some("fold:0x8000000000")), m(Base::Fixed(0x80_0000_0000), Form::Fold));
        assert_eq!(parse(Some("0x0")), None);
        assert_eq!(parse(Some("yes")), None);
    }
}
