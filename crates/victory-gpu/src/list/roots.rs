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
    set_roots(compute).to_vec()
}

/// [`parameters`] without a heap allocation: a signature has at most 64
/// slots and a draw sets a handful.
fn set_roots(compute: bool) -> smallvec::SmallVec<[(u32, u64); 16]> {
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
/// Stamps the resolved 64-bit Vulkan device address of each buffer/CBV view
/// into bytes `+16..+24` of every 32-byte descriptor slot in the table
/// starting at `table_host`, so shaders with `Source::Loaded` descriptors can
/// dereference the underlying buffer directly on the GPU.
fn stamp_table_slots(table_host: u64) {
    if table_host < 0x10000 {
        return;
    }
    // Check if slot 0..3 looks like a descriptor table before scanning.
    let is_table = (0..4u64).any(|i| crate::descriptor::view(table_host + i * 32).is_some());
    dump_table(table_host);
    if !is_table {
        return;
    }
    for i in 0..16u64 {
        stamp_slot(table_host + i * 32, true);
    }
}

/// What [`stamp_slot`] left in a slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Stamp {
    /// Not a view, or one with no device address.
    Nothing,
    /// Carries its device address (and its texture slot, if it has a texture).
    Done,
    /// Carries its device address and texture slot `0` (the stand-in): a
    /// texture view stamped with `textures: false`, its image still to make.
    Owed,
}

/// Stamps one 32-byte descriptor slot (see [`stamp_table_slots`]).
/// `textures: false` leaves out the image a texture view needs (making it is
/// the slow part, see `heap_roots`) and writes texture slot `0`.
pub(super) fn stamp_slot(slot_addr: u64, textures: bool) -> Stamp {
    use crate::descriptor::View;
    crate::counters::stamp_called();
    {
        let Some(view) = crate::descriptor::view(slot_addr) else {
            return Stamp::Nothing;
        };
        let target_host = match view {
            View::Constant(buf, _) => Some(buf),
            View::Placed(_, _, desc) => {
                let buf = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                (buf != 0).then_some(buf)
            }
            View::Shader(res, _) | View::Unordered(res, _, _) => {
                crate::resource::buffer_address(res as super::This)
            }
            _ => None,
        };
        // A texture view left for later: its memory is imported (one Vulkan
        // allocation per texture, ~1.7 ms) with its image, not now.
        // Only the placed ones: a resource's image (`View::Shader`) exists
        // already (a render target a compute pass reads as data, not a
        // texture to wait for), and a stand-in there froze the GPU.
        let owed = !textures
            && matches!(view, View::Placed(false, res_words, _)
                if crate::resource::ResourceDesc::from_words(res_words).vulkan_image().is_ok());
        let dev_addr = match target_host {
            Some(buf) if buf >= 0x10000 && !owed => {
                let _ = crate::resource::import_at(buf);
                crate::resource::device_address_of(buf)
            }
            _ => 0,
        };
        let tex_slot = match view {
            // The stand-in until the image exists.
            _ if owed => 0,
            View::Shader(res, _) if res != 0 && target_host.is_none() => {
                crate::pipeline::vulkan::bind_sampled_texture(res)
            }
            View::Placed(false, res_words, view_words) => {
                let addr = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
                let desc = crate::resource::ResourceDesc::from_words(res_words);
                if desc.vulkan_image().is_ok() {
                    crate::pipeline::vulkan::bind_placed_texture(addr, &desc)
                } else {
                    0
                }
            }
            _ => 0,
        };
        // SAFETY: `slot_addr` is a valid 32-byte descriptor slot in title
        // memory (verified by `descriptor::view`): bytes 16..24 hold the
        // resolved buffer device address and bytes 24..28 hold the Set 1
        // texture slot index (`1..=255`, or `0` for stand-in).
        unsafe {
            ((slot_addr + 16) as *mut u64).write_unaligned(dev_addr);
            ((slot_addr + 24) as *mut u32).write_unaligned(tex_slot);
        }
        crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, slot_addr + 16, 12);
        // What the shader will *read* back, once, per stamped slot: the tag
        // check and the resolved address are the two things its indirection
        // depends on, and a stamp that loses its value (title memory copied
        // over, a second table at the same address) is invisible otherwise.
        // Only a stamp that did *not* survive is a warning: a correct one is
        // every slot of every frame, and 2000 of those lines pushed a run's
        // real error out of `report.txt`'s `last output`.
        if dev_addr != 0 {
            use rustc_hash::FxHashSet as HashSet;
            use std::sync::OnceLock;
            static SAID: OnceLock<Mutex<HashSet<(u64, u64)>>> = OnceLock::new();
            let seen = SAID.get_or_init(|| Mutex::new(HashSet::default()));
            let first = seen.lock().insert((slot_addr, dev_addr));
            if first {
                // SAFETY: the slot is the 32-byte descriptor slot just
                // written, in title memory.
                let (tag, read) = unsafe {
                    (
                        (slot_addr as *const u32).read_unaligned(),
                        ((slot_addr + 16) as *const u64).read_unaligned(),
                    )
                };
                let tagged = tag == 0x4549_5676;
                if !tagged || read != dev_addr {
                    tracing::warn!(
                        slot = format_args!("{slot_addr:#x}"),
                        tag = format_args!("{tag:#x}"),
                        stamped = format_args!("{dev_addr:#x}"),
                        read_back = format_args!("{read:#x}"),
                        tagged,
                        "a descriptor slot's stamped address did not survive"
                    );
                }
            }
        }
        match (owed, dev_addr != 0) {
            (true, _) => Stamp::Owed,
            (false, true) => Stamp::Done,
            (false, false) => Stamp::Nothing,
        }
    }
}

/// One line per distinct table (the first 24): its first four slots, which
/// are view records, and what each constant-buffer view holds -- the values
/// a blit pass multiplies by, read when the root argument is set.
fn dump_table(table_host: u64) {
    // How often each table has been published, not just whether it has: a CBV
    // that reads as zeros the first frame may be filled on the next, and one
    // dump per address cannot tell a buffer that is late from one that is
    // never written. The first three publishes of a table and every sixtieth
    // after that are worth a line; the rest are the same fact again.
    static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut seen = SEEN.lock();
        if seen.len() >= 24 && !seen.iter().any(|(at, _)| *at == table_host) {
            return;
        }
        match seen.iter_mut().find(|(at, _)| *at == table_host) {
            Some((_, n)) => {
                *n += 1;
                *n
            }
            None => {
                seen.push((table_host, 1));
                1
            }
        }
    };
    if times > 3 && !times.is_multiple_of(60) {
        return;
    }
    let mut bytes = [0u8; 128];
    // SAFETY: the table is title memory `stamp_table_slots` reads and writes
    // in place; on this target `host::read_into` is a stub that reads nothing.
    unsafe { std::ptr::copy_nonoverlapping(table_host as *const u8, bytes.as_mut_ptr(), 128) };
    let words: Vec<String> = bytes
        .chunks_exact(4)
        .map(|w| format!("{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
        .collect();
    let views: Vec<bool> = (0..4u64)
        .map(|i| crate::descriptor::view(table_host + i * 32).is_some())
        .collect();
    // What each constant-buffer view points at: the values a shader's
    // `s_buffer_load` reads, which is the colour a blit pass writes.
    let constants: Vec<(u64, u64, u64, Vec<String>)> = (0..4u64)
        .filter_map(|i| match crate::descriptor::view(table_host + i * 32) {
            Some(crate::descriptor::View::Constant(buf, size)) if buf >= 0x10000 => {
                let mut cb = [0u8; 64];
                // SAFETY: a buffer a title CBV names, in title memory.
                unsafe { std::ptr::copy_nonoverlapping(buf as *const u8, cb.as_mut_ptr(), 64) };
                let floats = cb
                    .chunks_exact(4)
                    .map(|w| format!("{}", f32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                    .collect();
                // The address matters as much as the values: a CBV that reads
                // as zeros is either a buffer the title has not filled yet or
                // one whose bytes are not where the shader looks, and only the
                // address tells those apart.
                Some((i, buf, u64::from(size), floats))
            }
            _ => None,
        })
        .collect();
    // What a *vertex* program does with this table, when it is not a table at
    // all: the emitted module reads dword 0 as a buffer descriptor and derives
    // `stride = (dword0 >> 3) & 60` and `count = (dword0 >> 7) & 0x1ffffffc`,
    // then indexes rows at `base + stride * vertexIndex`. Printing those two
    // numbers beside the bytes is what lets a reader compare them with the
    // vertex view this backend bound -- a stride of 28 and a stride of 24 are
    // two different vertex streams, and a frame that draws nothing is what
    // reading the wrong one looks like.
    let first = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let stride = (first >> 3) & 60;
    let count = (first >> 7) & 0x1ff_ffffc;
    tracing::info!(
        table = format_args!("{table_host:#x}"),
        times,
        views = ?views,
        constants = ?constants,
        as_buffer = %format_args!("stride={stride} count={count}"),
        words = ?words,
        "a root table's first four slots"
    );
}

fn content_of(address: u64) -> u64 {
    // A render target or depth view: the resource's bytes rather than the
    // record's.
    if let Some(record) = crate::descriptor::rtv_record(address)
        .or_else(|| crate::descriptor::dsv_record(address))
    {
        if let Some(at) = crate::resource::buffer_address(record.resource) {
            return at;
        }
    }
    // Descriptor tables keep their table base address and get their slots'
    // resolved device addresses stamped at +16 per 32-byte slot.
    address
}

pub(crate) fn publish() -> u32 {
    {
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
    victory_vulkan::pipeline::write_parameters(&device_words(false))
}

/// The compute root arguments' slice, written by [`publish_compute`]: what a
/// compute bind re-binds its sets at.
static COMPUTE_OFFSET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [`publish`] for the compute root arguments: a slice of its own, so a
/// dispatch reads what `SetComputeRoot*` stated and a draw does not.
pub(crate) fn publish_compute() -> u32 {
    let at = victory_vulkan::pipeline::write_compute_parameters(&device_words(true));
    COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
    at
}

/// The slice the compute root arguments in force were last written to.
pub(crate) fn compute_offset() -> u32 {
    COMPUTE_OFFSET.load(std::sync::atomic::Ordering::Relaxed)
}

/// The root arguments in force as the device addresses a shader reads.
fn device_words(compute: bool) -> smallvec::SmallVec<[(u32, u64); 16]> {
    let mut words: smallvec::SmallVec<[(u32, u64); 16]> = set_roots(compute)
        .into_iter()
        .map(|(slot, address)| (slot, content_of(address)))
        .map(|(slot, at)| {
            let imported = crate::resource::import_at(at);
            stamp_table_slots(at);
            crate::resource::note_published(slot, at, imported);
            (slot, crate::resource::device_address_of(at))
        })
        .collect();
    words.extend(super::heap_roots::word());
    words
}
