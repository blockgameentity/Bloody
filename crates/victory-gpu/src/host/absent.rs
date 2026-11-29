//! The D3D12-shaped helpers, for a target with no host D3D12.
//!
//! `victory-gpu`'s portable half (`primitive`, `signature`, `root`, `object`,
//! `device`, `resource`, `list`) is the console's *own* object model: it names
//! `ID3D12Device` and `ID3D12Resource` because that is the API the title calls,
//! not because it calls into host D3D12. Compiling it needs those names to
//! exist, so this module gives them the two shapes the portable half actually
//! asks for, and nothing else.
//!
//! **It does not pretend to work.** Every function here reports "no host
//! device", which is what `host::host()` answers on a machine without D3D12,
//! and the callers already handle it: `view_format` returns `None` (a typed
//! view needs no format), `read_into` returns `false` (the value is not
//! readable), `committed` returns `false`. A frame cannot be drawn through
//! this module; it exists so the parts of the crate that *can* be ported
//! compile and their tests run, which is the precondition for porting them.
//!
//! `victory-vulkan` is what replaces the rest, and when it has a one-to-one
//! target for each `host::` call here, this file goes away.

/// Whether there is a host D3D12 device. There is not, on this target.
pub fn is_present() -> bool {
    false
}

/// Reads `bytes` from `address` into `out`: impossible with no host device, so
/// the caller's fallback is taken (a value that cannot be read is "wait").
pub fn read_into(_address: *const u8, _out: &mut [u8]) -> bool {
    false
}

/// Whether host memory at `address` has been committed for `bytes`.
pub fn committed(_address: *const u8, _bytes: usize) -> bool {
    false
}

/// The log a defragmentation would write, which never runs here.
pub fn log_defrag_counters() {}

/// The failure hook a host D3D12 layer would install; nothing to install.
pub fn on_failure() {}
