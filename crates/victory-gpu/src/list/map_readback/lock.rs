//! Which of the title's locks a texture `Map` serves.
//!
//! `tex_lock` (rva 0x5121690) calls `Map(resource, 0, &range, lock)`: the out pointer is the
//! title's 64-byte lock itself. `lock + 0x30` is the title's texture, whose `+ 0x20` is the D3D
//! resource, and `lock + 0x3c` the mode the caller asked for. `range.Begin` is the offset the title
//! adds to the answer. Rule from vodka (`larp-gpu/src/copyback.rs`, `lock_mode`, GPL-3.0), checked
//! against this build's own code.

/// `lock + 0x3c`: the title only reads (2 write, 3 both, 4 discard, 5 no-overwrite).
pub(super) const READ: u8 = 1;

/// The mode of the lock at `out`, or `None` when `out` is no lock of `resource`. `peek` copies
/// title memory and answers false where there is none.
pub(super) fn mode(resource: usize, out: u64, peek: impl Fn(u64, &mut [u8]) -> bool) -> Option<u8> {
    let mut lock = [0u8; 64];
    if out == 0 || !peek(out, &mut lock) {
        return None;
    }
    let texture = u64::from_le_bytes(lock[0x30..0x38].try_into().ok()?);
    if texture == 0 {
        return None;
    }
    let mut held = [0u8; 8];
    let mine = peek(texture.wrapping_add(0x20), &mut held) && u64::from_le_bytes(held) == resource as u64;
    mine.then_some(lock[0x3c])
}

/// `D3D12_RANGE::Begin` of the read range, 0 for none.
pub(super) fn begin(range: u64, peek: impl Fn(u64, &mut [u8]) -> bool) -> u64 {
    let mut begin = [0u8; 8];
    if range == 0 || !peek(range, &mut begin) {
        return 0;
    }
    u64::from_le_bytes(begin)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Title memory with a lock at 0x1000 of the texture at 0x2000 over resource 0x77.
    fn memory(mode: u8) -> impl Fn(u64, &mut [u8]) -> bool {
        move |at, buf| {
            let mut lock = [0u8; 64];
            lock[0x30..0x38].copy_from_slice(&0x2000u64.to_le_bytes());
            lock[0x3c] = mode;
            match at {
                0x1000 => buf.copy_from_slice(&lock[..buf.len()]),
                0x2020 => buf.copy_from_slice(&0x77u64.to_le_bytes()),
                0x3000 => buf.copy_from_slice(&0x40u64.to_le_bytes()),
                0x4000 => buf.fill(0),
                _ => return false,
            }
            true
        }
    }

    #[test]
    fn only_a_lock_of_this_resource_has_a_mode() {
        assert_eq!(mode(0x77, 0x1000, memory(1)), Some(READ));
        assert_eq!(mode(0x77, 0x1000, memory(4)), Some(4));
        assert_eq!(mode(0x78, 0x1000, memory(1)), None, "another resource's lock");
        assert_eq!(mode(0x77, 0, memory(1)), None, "no out pointer");
        assert_eq!(mode(0x77, 0x4000, memory(1)), None, "no texture in it");
        assert_eq!(mode(0x77, 0x9000, memory(1)), None, "unreadable");
    }

    #[test]
    fn the_range_start_is_read_and_absent_means_zero() {
        assert_eq!(begin(0x3000, memory(1)), 0x40);
        assert_eq!(begin(0, memory(1)), 0);
        assert_eq!(begin(0x9000, memory(1)), 0);
    }
}
