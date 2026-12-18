//! `VICTORY_TYPED_LOAD_R8` (opt-in, `=1`; a translation key): the outlined typed load (`typed_ld`) branches
//! once on the run-time format code and, for `R8_UINT`, returns `(x, 0, 0, 1)` straight from the element's
//! first byte. Every other code runs the generic body.
//!
//! The generic body makes one `typed_dec` call per named channel. Each call evaluates the UNORM divide, the
//! SNORM sign-extend and clamp, the f16 unpack and the 11/10-bit float decode for every kind, then selects
//! one; `buffer_load_format_x` on an `R8_UINT` view (`CS_Primary_GatherCopy`) needs none of it. The format has
//! no Y, Z or W, which read 0, 0 and the integer 1, and as a UINT format its d16 pairs pack as integers.
//! Address, bounds, the guarded dword load, the shift to the element and the register writes of the site are
//! the same for both arms; only the final value is chosen by the (uniform) code.

use std::cell::Cell;

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::super::Emitter;
use super::super::typed_format_conv::Parts;

/// `R8_UINT`: one channel, 8-bit class, UINT kind (`cnt - 1 | cls << 2 | kind << 4`).
pub(crate) const R8_UINT: u32 = 48;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

fn enabled() -> bool {
    FORCE
        .with(Cell::get)
        .unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_LOAD_R8").is_some_and(|v| v == "1"))
}

impl Emitter<'_> {
    /// The `typed_ld` result vector: `n` converted channels (d16: the packed half pairs) of the element
    /// whose two dwords, shifted to the element, are `w`.
    pub(in crate::emitter) fn typed_ld_vec(
        &mut self,
        b: &mut Builder,
        p: Parts,
        w: [Id; 2],
        n: usize,
        d16: bool,
    ) -> Id {
        if !enabled() {
            return self.typed_ld_generic(b, p, w, n, d16);
        }
        let u32_4 = self.types.u32_4;
        let out = self.new_variable(b, u32_4);
        let want = b.constant_u32(R8_UINT);
        let r8 = b.iequal(self.types.bool_, p.code, want);
        self.flush_and_clear_ssa(b);
        let (one, all, done) = (
            b.reserve_label().label,
            b.reserve_label().label,
            b.reserve_label().label,
        );
        let (one_at, all_at, done_at) = (b.at(one), b.at(all), b.at(done));
        b.selection_merge(done_at, 0);
        b.branch_conditional(r8, one_at, all_at);
        for (label, fast) in [(one, true), (all, false)] {
            b.label(label);
            self.block = label;
            let vec = if fast {
                self.r8_vec(b, w[0], n, d16)
            } else {
                self.typed_ld_generic(b, p, w, n, d16)
            };
            b.store(out, vec);
            self.flush_and_clear_ssa(b);
            b.branch(done_at);
        }
        b.label(done);
        self.block = done;
        b.load(u32_4, out)
    }

    /// `(x, 0, 0, 1)` of an `R8_UINT` element in the generic body's layout: channels `0..n` as registers, or
    /// with `d16` as `lo | hi << 16` integer pairs (an odd last channel pairs with zero).
    fn r8_vec(&mut self, b: &mut Builder, w0: Id, n: usize, d16: bool) -> Id {
        let u32_ = self.types.u32_;
        let zero = b.constant_u32(0);
        let ff = b.constant_u32(0xFF);
        let x = b.bitwise_and(u32_, w0, ff);
        let mut vals = [x, zero, zero, b.constant_u32(1)];
        for v in vals.iter_mut().skip(n) {
            *v = zero;
        }
        let mut out = [zero; 4];
        if !d16 {
            out = vals;
        } else {
            let sixteen = b.constant_u32(16);
            for (j, slot) in out.iter_mut().enumerate().take(n.div_ceil(2)) {
                // Only x and w are non-zero: x pairs with y = 0, and w (channel 3) sits in register 1's high half.
                *slot = if j == 0 {
                    x
                } else if n == 4 {
                    b.shift_left(u32_, vals[3], sixteen)
                } else {
                    zero
                };
            }
        }
        b.composite_construct(self.types.u32_4, &out)
    }
}
