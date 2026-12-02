//! The root arguments a title has set, as the addresses a shader reads.
//!
//! A console `SetGraphicsRootDescriptorTable`/`ShaderResourceView`/`Constant\
//! BufferView`/`UnorderedAccessView` states a *GPU address*, and the emitted
//! module reads it from a runtime array of `u64`s in descriptor set 0. So the
//! block behind that array must hold what the title set, or every address a
//! shader converts out of it is zero.
//!
//! This module is that state on every target. The Windows host path keeps its
//! own copy in `crate::draw::State` and still uses it; this one exists because
//! the Vulkan path needs the block filled whether or not a host list is
//! compiled in, and it is what `publish` writes into the mapped block.
//!
//! Why it matters, measured: this title's vertex pipeline declares no vertex
//! attributes at all (`attributes=[]`, `stride=24` from its input elements), so
//! its positions are not fetched -- they come out of the root arguments. An
//! empty block is a zero clip position, no fragment, and a black frame.

use parking_lot::Mutex;

/// The most root parameters any signature here declares: a console signature
/// has at most 64, and a block of 64 addresses is 512 bytes.
const SLOTS: usize = 64;

/// What a root argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Root {
    /// Not set.
    None,
    /// The address of a buffer, view or descriptor table.
    Address(u64),
}

/// The graphics and compute root arguments in force.
static ROOTS: Mutex<[[Root; SLOTS]; 2]> = Mutex::new([[Root::None; SLOTS]; 2]);

/// Which array a call names.
fn which(compute: bool) -> usize {
    usize::from(compute)
}

/// Records `address` at `slot`, refusing a slot past the block rather than
/// wrapping into its neighbour.
pub(crate) fn set(compute: bool, slot: u32, address: u64) {
    // The title states a CPU address; a shader needs the device address of the
    // same bytes (`resource::device_address_of`).
    let address = if address == 0 {
        0
    } else {
        crate::resource::device_address_of(address)
    };
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SET: AtomicU64 = AtomicU64::new(0);
        let n = SET.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 12 || n.is_power_of_two() {
            tracing::info!(
                slot,
                address = format_args!("{address:#x}"),
                set = n,
                "a root argument"
            );
        }
    }
    let at = slot as usize;
    if at >= SLOTS {
        return;
    }
    ROOTS.lock()[which(compute)][at] = if address == 0 {
        Root::None
    } else {
        Root::Address(address)
    };
}

/// Every set root argument, as `(slot, address)` pairs.
pub(crate) fn parameters(compute: bool) -> Vec<(u32, u64)> {
    let roots = ROOTS.lock()[which(compute)];
    roots
        .iter()
        .enumerate()
        .filter_map(|(slot, root)| match root {
            Root::None => None,
            Root::Address(address) => Some((slot as u32, *address)),
        })
        .collect()
}

/// Writes the block a shader reads with the arguments in force.
///
/// Called after every root-argument call and once per pass: a draw between two
/// binds sees the second, and a pass whose targets came after its binds still
/// gets the block it needs.
pub(crate) fn publish() {
    victory_vulkan::pipeline::write_parameters(&parameters(false));
}
