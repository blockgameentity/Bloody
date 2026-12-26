//! Which tables `VICTORY_HUGE_TABLES=1` puts on 2 MiB pages (`victory_core::huge`): the recent root tables' array and
//! the statics a stamp reads (the dirty filter, freed-entry counts, epochs, write generations: ~20 MiB of `.bss`).
//!
//! Left out, as both are large and mostly never touched: the GPU-write book (32 MiB) and the stage histograms (15 MiB).

/// Collapses them on a thread of its own, once. `recent`: the recent array's `[start, end)`.
pub(crate) fn start(recent: (usize, usize)) {
    #[cfg(target_os = "linux")]
    if victory_core::huge::enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let mut ranges = vec![("recent tables", recent.0, recent.1)];
            ranges.extend(without(bss(), &mut [crate::gpu_writes::book_span(), crate::counters::hists_span()]).map(|(a, b)| ("statics", a, b)));
            // SAFETY: the array is never freed (its mapping is this switch's own) and the statics are the program's.
            unsafe { victory_core::huge::collapse_later(ranges) };
        });
    }
    let _ = recent;
}

/// The program's zero-initialised statics.
#[cfg(target_os = "linux")]
pub(crate) fn bss() -> (usize, usize) {
    // The linker's own symbols; only their addresses mean something.
    unsafe extern "C" {
        static __bss_start: u8;
        static _end: u8;
    }
    (&raw const __bss_start as usize, &raw const _end as usize)
}

/// `all` less the parts in `cut`.
#[cfg(any(target_os = "linux", test))]
fn without(all: (usize, usize), cut: &mut [(usize, usize)]) -> impl Iterator<Item = (usize, usize)> {
    cut.sort_unstable();
    let mut out = Vec::new();
    let mut at = all.0;
    for &mut (a, b) in cut {
        if a > at {
            out.push((at, a.min(all.1)));
        }
        at = at.max(b);
    }
    if at < all.1 {
        out.push((at, all.1));
    }
    out.into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_big_cold_statics_are_cut_out() {
        let got = |cut: &mut [(usize, usize)]| without((10, 100), cut).collect::<Vec<_>>();
        assert_eq!(got(&mut [(60, 70), (20, 30)]), [(10, 20), (30, 60), (70, 100)]);
        assert_eq!(got(&mut [(5, 30), (90, 120)]), [(30, 90)]);
        assert_eq!(got(&mut []), [(10, 100)]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_large_statics_lie_in_the_bss() {
        let (a, b) = bss();
        for (s, e) in [crate::gpu_writes::book_span(), crate::counters::hists_span()] {
            assert!(a <= s && e <= b && e - s > 8 << 20, "{s:#x}..{e:#x} in {a:#x}..{b:#x}");
        }
    }
}
