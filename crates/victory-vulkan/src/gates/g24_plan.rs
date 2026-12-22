//! The arithmetic of G24, with no device: which title address each small object is placed at and
//! which words of it the transform touches. `g24_cpu` proves the bounds.

/// One small object, the console's page: the title maps its memory in pages of this size.
pub(super) const OBJECT: u64 = 64 << 10;
/// Words the transform moves in one object: the first half into the second.
pub(super) const WORDS: u32 = (OBJECT / 2 / 8) as u32;
/// Byte offset of the destination half.
pub(super) const DST: u64 = OBJECT / 2;

/// Where object `i` of `n` is placed, in slots of `stride` bytes: a permutation (any step coprime
/// with `n`), so that neighbours in memory are not neighbours in address, as
/// `XMemMapPhysicalPages` allows.
pub(super) fn slot(i: u64, n: u64) -> u64 {
    let mut step = n / 3 + 1;
    while gcd(step, n) != 1 {
        step += 1;
    }
    (i * step) % n
}

/// The slot object `i` moves to in the remap pass: the permutation run backwards.
pub(super) fn remapped(i: u64, n: u64) -> u64 {
    n - 1 - slot(i, n)
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The objects the GPU reads back: `count` of them spread over `0..n`.
pub(super) fn sample(n: u64, count: u64) -> impl Iterator<Item = u64> {
    let count = count.min(n);
    (0..count).map(move |k| k * n / count)
}

/// `name` from the environment, default `d`, held to `lo..=hi`.
pub(super) fn bounded(value: Option<&str>, d: u64, lo: u64, hi: u64) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(d).clamp(lo, hi)
}

/// `Used` of the `BAR1 Memory Usage` section of `nvidia-smi -q -d MEMORY`, in MiB.
pub(super) fn bar1_used(text: &str) -> Option<u64> {
    let section = text.split("BAR1 Memory Usage").nth(1)?;
    let line = section.lines().find(|l| l.trim_start().starts_with("Used"))?;
    line.split(':').nth(1)?.split_whitespace().next()?.parse().ok()
}
