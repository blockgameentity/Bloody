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
    // The title states a CPU address, and it stays one here: `content_of`
    // resolves a descriptor slot by *reading* it, which needs the pointer. The
    // conversion to the device address a shader dereferences happens once, in
    // `publish`.
    let address = address;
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
/// The device address a root argument's *content* deserves.
///
/// The bytes a root argument points at are not always the thing a shader
/// reads. For a slot the title set with a descriptor table, the argument is the
/// address of a **descriptor slot**, not of a buffer, and the descriptor in it
/// names the buffer. Writing the slot's own address hands the shader a
/// descriptor's bytes as if they were vertices, which reads as garbage and
/// rasterises nothing.
///
/// So a slot whose bytes are one of our view records is replaced by the address
/// of the resource it describes. That is the one shape this backend has ever
/// written into a descriptor (`descriptor::create_srv`), and a slot holding
/// anything else is written as it stands.
fn content_of(address: u64) -> u64 {
    use crate::descriptor::View;
    // A descriptor slot the title wrote (`create_srv`, `create_cbv`, ...):
    // `View::Constant` already carries the address its bytes start at, which is
    // what a shader dereferences through the block.
    if let Some(View::Constant(at, _)) = crate::descriptor::view(address) {
        return at;
    }
    // A render target or depth view: the resource's bytes rather than the
    // record's.
    if let Some(record) = crate::descriptor::rtv_record(address)
        .or_else(|| crate::descriptor::dsv_record(address))
    {
        if let Some(at) = crate::resource::buffer_address(record.resource) {
            return at;
        }
    }
    // Anything else -- a table base, a placed range -- is the title's own
    // address, already in device terms where it needs to be.
    address
}

pub(crate) fn publish() {
    {
        // What slot 0 resolves to, once per run: the vertex shader's clip
        // position is a buffer read through it, so a descriptor that is not the
        // title's data is a black frame with no validation error.
        use std::sync::atomic::{AtomicU64, Ordering as O};
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, O::Relaxed) + 1;
        if n <= 3 || n == 8 || n == 32 {
            let all = parameters(false);
            let resolved: Vec<(u32, String)> = all
                .iter()
                .map(|(slot, at)| (*slot, format!("{:#x} -> {:#x}", at, content_of(*at))))
                .collect();
            tracing::warn!(publish = n, resolved = ?resolved, "root parameters at publish");
        }
    }
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            let all = parameters(false);
            tracing::info!(publishes = n, words = ?all, "the block a frame reads");
        }
    }
    let words: Vec<(u32, u64)> = parameters(false)
        .into_iter()
        .map(|(slot, address)| (slot, content_of(address)))
        // The address a shader is handed must be one `OpConvertUToPtr` can
        // dereference: a mirrored heap's, an imported range's, or nothing. A
        // title pointer in neither is read as device memory at 0x7ff2...,
        // which faults the GPU and loses the device four seconds into the
        // frame -- measured at frame 3, the first draw whose clip position is
        // a real `buffer_load`. So the range is imported here, exactly as
        // `list::views` imports a vertex buffer's, and the shader gets the
        // address the driver gave those pages.
        .map(|(slot, at)| {
            let imported = crate::resource::import_at(at);
            crate::resource::note_published(slot, at, imported);
            (slot, crate::resource::device_address_of(at))
        })
        .collect();
    victory_vulkan::pipeline::write_parameters(&words);
}
