//! `VICTORY_TYPED_STORE_R8` (opt-in, `=1`; a translation key): a typed store naming XYZW
//! into a view whose run-time format code is `R8_UINT` encodes X only. The format lacks Y, Z and
//! W, whose encodes OR zero values and zero masks into the fields. Every other code keeps the four
//! encodes, and the store rounds (offset, masks, bounds, guard) are the same for both.

use std::cell::Cell;

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::super::Emitter;
use super::super::typed_format_conv::Parts;

/// `R8_UINT`: one channel, 8-bit class, UINT kind.
const R8_UINT: u32 = 48;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

fn enabled() -> bool {
    FORCE.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_STORE_R8").is_some_and(|v| v == "1"))
}

impl Emitter<'_> {
    /// `(v0, m0, v1, m1)` of the `n` named channels, before the element's shift.
    pub(super) fn encode_store_channels(
        &mut self,
        b: &mut Builder,
        p: Parts,
        raws: &[Id],
        n: usize,
        d16: bool,
        is_sint: Id,
    ) -> Id {
        if n != 4 || !enabled() {
            return self.encode_channels(b, p.code, raws, n, d16, is_sint);
        }
        let u32_4 = self.types.u32_4;
        let out = self.new_variable(b, u32_4);
        let want = b.constant_u32(R8_UINT);
        let r8 = b.iequal(self.types.bool_, p.code, want);
        self.flush_and_clear_ssa(b);
        let (one, all, done) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (one_at, all_at, done_at) = (b.at(one), b.at(all), b.at(done));
        b.selection_merge(done_at, 0);
        b.branch_conditional(r8, one_at, all_at);
        for (label, channels) in [(one, 1), (all, n)] {
            b.label(label);
            self.block = label;
            let acc = self.encode_channels(b, p.code, raws, channels, d16, is_sint);
            b.store(out, acc);
            self.flush_and_clear_ssa(b);
            b.branch(done_at);
        }
        b.label(done);
        self.block = done;
        b.load(u32_4, out)
    }
}
