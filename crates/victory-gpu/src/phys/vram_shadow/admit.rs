//! Which program may have which of its ranges in video memory: the lists of `counters.rs` (small and medium ranges) and `wide.rs`.

use std::cell::Cell;

use super::{RangeCfg, kernel_allowed, medium_kernels, small_kernels, steady, wide};

/// How a range under the large minimum is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Made {
    Small,
    /// A small one of `wide.rs`.
    Wide,
    /// With trapped pages.
    Medium,
}

/// What the kernel lists say of a program: whether it proposes its small and its medium ranges, whether the CPU reads what it writes, and
/// the longest of its wide ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kernel {
    pub(super) small: bool,
    pub(super) medium: bool,
    pub(super) read_back: bool,
    pub(super) wide: u64,
}

/// Programs a thread remembers the lists' answer for.
const KEPT: usize = 64;

/// `of(hash)`, kept per thread: the lists do not change in a run. A hash is 16 digits; any other name is asked each time.
#[inline]
fn kept(hash: &str, of: impl FnOnce(&str) -> Kernel) -> Kernel {
    thread_local! {
        static KERNELS: [Cell<Option<(u128, Kernel)>>; KEPT] = const { [const { Cell::new(None) }; KEPT] };
    }
    let Ok(name) = <[u8; 16]>::try_from(hash.as_bytes()) else { return of(hash) };
    let name = u128::from_le_bytes(name);
    let at = ((name as u64 ^ (name >> 64) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
    KERNELS.with(|k| match k[at].get() {
        Some((n, kernel)) if n == name => kernel,
        _ => {
            let kernel = of(hash);
            k[at].set(Some((name, kernel)));
            kernel
        }
    })
}

/// The program bound on `list`.
pub(super) fn kernel_kind(list: usize, program: Option<Option<&std::sync::Arc<str>>>) -> Kernel {
    let (small, medium) = (small_kernels(), medium_kernels());
    let of = |h: &str| Kernel { small: kernel_allowed(small, h), medium: kernel_allowed(medium, h), read_back: steady::reads_back(h), wide: wide::max_of(h) };
    let of = |h: &str| if crate::compute_hooks::LIST_HOOKS_V2.on() { kept(h, of) } else { of(h) };
    let found = match program {
        Some(bound) => bound.map(|h| of(h)),
        None if crate::placement_kernels::audit_label_cache_on() => crate::indirect_audit::with_compute_shader(list, |h, _| of(h)),
        None => crate::indirect_audit::current_compute_shader(list).map(|(h, _, _)| of(&h)),
    };
    found.unwrap_or(Kernel { small: small.is_empty(), medium: medium.is_empty(), read_back: false, wide: 0 })
}

impl RangeCfg {
    /// What the program `k` proposes a listed range of `len` bytes as.
    pub(super) fn admits(&self, k: &Kernel, len: u64) -> Option<Made> {
        if len <= self.small_max {
            k.small.then_some(Made::Small)
        } else if len <= k.wide {
            Some(Made::Wide)
        } else {
            (k.medium && self.is_medium(len)).then_some(Made::Medium)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_program_answers_as_the_lists_do() {
        let ask = |list: usize, on: bool| {
            crate::compute_hooks::LIST_HOOKS_V2.force(Some(on));
            let k = kernel_kind(list, None);
            crate::compute_hooks::LIST_HOOKS_V2.force(None);
            k
        };
        let _serial = crate::test_serial::lock();
        let list = 0x5c4d_0000;
        // More programs than places, listed ones among them, and a name that is no hash.
        let listed = ["151fe94a551b2bbe", "1436802b00000000", "065f7f6b00000000", "d840c79500000000", "151fe94a"].map(String::from);
        let names: Vec<String> = listed.into_iter().chain((0..200u64).map(|n| format!("{:016x}", n.wrapping_mul(0x9e37_79b9_7f4a_7c15)))).collect();
        for _ in 0..3 {
            for name in &names {
                crate::indirect_audit::note_compute_pipeline(list, name, true);
                assert_eq!(ask(list, true), ask(list, false), "{name}");
            }
        }
    }
}
