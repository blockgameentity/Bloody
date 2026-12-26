//! Which program may have which of its ranges in video memory: the lists of `counters.rs` (small and medium ranges) and `wide.rs`.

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
#[derive(Clone, Copy, Debug)]
pub(super) struct Kernel {
    pub(super) small: bool,
    pub(super) medium: bool,
    pub(super) read_back: bool,
    pub(super) wide: u64,
}

/// The program bound on `list`.
pub(super) fn kernel_kind(list: usize, program: Option<Option<&std::sync::Arc<str>>>) -> Kernel {
    let (small, medium) = (small_kernels(), medium_kernels());
    let of = |h: &str| Kernel { small: kernel_allowed(small, h), medium: kernel_allowed(medium, h), read_back: steady::reads_back(h), wide: wide::max_of(h) };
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
