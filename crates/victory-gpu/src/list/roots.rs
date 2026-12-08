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

use std::collections::HashMap;

use parking_lot::Mutex;

/// The most root parameters any signature here declares: a console signature
/// has at most 64, and a block of 64 addresses is 512 bytes.
const SLOTS: usize = 64;

/// Maximum 32-bit constants in a single root parameter slot (D3D12's hard
/// limit for an entire root signature is 64 dwords).
const MAX_CONSTANTS: usize = 64;

/// First `u64` slot in the 1024-byte parameter slice that holds packed 32-bit
/// root constants (slots `0..64` are root parameter addresses/indices).
const CONSTANTS_BASE_SLOT: u32 = 64;

/// Total `u64` slots in one 1024-byte parameter slice.
const SLICE_U64_SLOTS: u32 = 128;

type ConstantSlot = ([u32; MAX_CONSTANTS], u8);
type ConstantSnapshot = smallvec::SmallVec<[(u32, [u32; MAX_CONSTANTS], u8); 4]>;

/// What a root argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Root {
    /// Not set.
    None,
    /// The address of a buffer, view or descriptor table.
    Address(u64),
    /// Inline 32-bit root constants (`Set*Root32BitConstant(s)`), stored in
    /// `Tables::constants` keyed by `(list, which, slot)`.
    Constants,
}

struct Tables {
    /// Graphics (`[0]`) and compute (`[1]`) root arguments per command list.
    lists: HashMap<usize, [[Root; SLOTS]; 2]>,
    /// Inline 32-bit root constants keyed by `(list, which, slot)`.
    /// `list == 0` holds the latest snapshot for `publish()` / `publish_compute()`.
    constants: HashMap<(usize, usize, u8), ConstantSlot>,
    /// Last published parameters-ring offset per command list (graphics `[0]`,
    /// compute `[1]`), so `SetPipelineState` / `OMSetRenderTargets` on one
    /// list never rebinds another concurrently-recording thread's root slice.
    offsets: HashMap<usize, [Option<u32>; 2]>,
    /// Currently bound root signature handle per command list (`[0]` graphics,
    /// `[1]` compute): per D3D12/D3D12X, re-binding the same signature is a
    /// no-op that preserves existing root arguments and inline constants.
    sigs: HashMap<usize, [usize; 2]>,
    /// Most recent graphics/compute snapshot for [`publish`] (`queue.rs`) and
    /// [`parameters`] (`frame_dump`).
    last: [[Root; SLOTS]; 2],
}

impl Tables {
    fn new() -> Self {
        Self {
            lists: HashMap::new(),
            constants: HashMap::new(),
            offsets: HashMap::new(),
            sigs: HashMap::new(),
            last: [[Root::None; SLOTS]; 2],
        }
    }
}

/// The graphics and compute root arguments in force, per command list.
static ROOTS: Mutex<Option<Tables>> = Mutex::new(None);

fn with_tables<R>(f: impl FnOnce(&mut Tables) -> R) -> R {
    let mut guard = ROOTS.lock();
    f(guard.get_or_insert_with(Tables::new))
}

/// Which array a call names.
fn which(compute: bool) -> usize {
    usize::from(compute)
}

/// Records `address` at `slot` for `list` (`is_table` only for
/// `Set*RootDescriptorTable`), refusing a slot past the block.
pub(crate) fn set_for(
    list: super::This,
    compute: bool,
    slot: u32,
    address: u64,
    is_table: bool,
) {
    if is_table && address >= 0x10000 {
        stamp_table_slots(address);
    }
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
    let root = if address == 0 {
        Root::None
    } else {
        Root::Address(address)
    };
    with_tables(|t| {
        let entry = t
            .lists
            .entry(list as usize)
            .or_insert([[Root::None; SLOTS]; 2]);
        entry[which(compute)][at] = root;
        t.last[which(compute)][at] = root;
    });
}

/// Records `address` at `slot` (legacy/test wrapper without a list handle).
#[allow(dead_code)]
pub(crate) fn set(compute: bool, slot: u32, address: u64) {
    set_for(std::ptr::null(), compute, slot, address, false);
}

/// Records inline 32-bit root constants at `(slot, offset..)` for `list`.
pub(crate) fn set_constants_for(
    list: super::This,
    compute: bool,
    slot: u32,
    offset: u32,
    values: &[u32],
) {
    let at = slot as usize;
    if at >= SLOTS || values.is_empty() {
        return;
    }
    let w = which(compute);
    let key = (list as usize, w, slot as u8);
    let last_key = (0usize, w, slot as u8);
    with_tables(|t| {
        let entry = t
            .lists
            .entry(list as usize)
            .or_insert([[Root::None; SLOTS]; 2]);
        let was_const = entry[w][at] == Root::Constants;
        entry[w][at] = Root::Constants;
        t.last[w][at] = Root::Constants;
        let slot_buf = t.constants.entry(key).or_insert(([0u32; MAX_CONSTANTS], 0));
        if !was_const {
            *slot_buf = ([0u32; MAX_CONSTANTS], 0);
        }
        let start = offset as usize;
        for (i, &v) in values.iter().enumerate() {
            let idx = start.saturating_add(i);
            if idx >= MAX_CONSTANTS {
                break;
            }
            slot_buf.0[idx] = v;
            slot_buf.1 = slot_buf.1.max((idx + 1) as u8);
        }
        let updated = *slot_buf;
        t.constants.insert(last_key, updated);
    });
}

/// Clears all root arguments for `list` (called on `Reset`).
pub(crate) fn clear_list(list: super::This) {
    let id = list as usize;
    with_tables(|t| {
        t.lists.remove(&id);
        t.offsets.remove(&id);
        t.sigs.remove(&id);
        t.constants.retain(|&(l, _, _), _| l != id);
    });
}

/// Binds `sig` as the graphics or compute root signature on `list`.
/// Per D3D12/D3D12X, re-binding the **same** signature is a no-op and preserves
/// existing root arguments & inline constants; only a different signature clears them.
pub(super) fn set_root_signature(list: super::This, compute: bool, sig: super::This) {
    let id = list as usize;
    let w = which(compute);
    let sig_id = sig as usize;
    let changed = with_tables(|t| {
        let entry = t.sigs.entry(id).or_insert([0, 0]);
        if entry[w] == sig_id {
            false
        } else {
            entry[w] = sig_id;
            true
        }
    });
    if changed {
        clear_kind(list, compute);
    }
}

/// Clears the graphics or compute root arguments for `list` (root-sig change).
pub(crate) fn clear_kind(list: super::This, compute: bool) {
    let id = list as usize;
    let w = which(compute);
    with_tables(|t| {
        if let Some(entry) = t.lists.get_mut(&id) {
            entry[w] = [Root::None; SLOTS];
        }
        if let Some(offs) = t.offsets.get_mut(&id) {
            offs[w] = None;
        }
        t.constants.retain(|&(l, kw, _), _| !(l == id && kw == w));
    });
}

/// Drops per-list root state when `list` is released.
pub(crate) fn drop_list(list: super::This) {
    clear_list(list);
}

/// Every set root argument, as `(slot, address)` pairs.
pub(crate) fn parameters(compute: bool) -> Vec<(u32, u64)> {
    let roots = with_tables(|t| t.last[which(compute)]);
    collect_roots(&roots).to_vec()
}

/// [`parameters`] without a heap allocation: a signature has at most 64
/// slots and a draw sets a handful.
fn collect_roots(roots: &[Root; SLOTS]) -> smallvec::SmallVec<[(u32, u64); 16]> {
    roots
        .iter()
        .enumerate()
        .filter_map(|(slot, root)| match root {
            Root::None | Root::Constants => None,
            Root::Address(address) => Some((slot as u32, *address)),
        })
        .collect()
}

fn snapshot_constants(t: &Tables, list: usize, w: usize, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    let mut out = ConstantSnapshot::new();
    for (slot, root) in roots.iter().enumerate() {
        if *root == Root::Constants
            && let Some(&(words, len)) = t.constants.get(&(list, w, slot as u8))
            && len > 0
        {
            out.push((slot as u32, words, len));
        }
    }
    out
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
    let Some(end) = crate::resource::readable_end(table_host) else {
        return;
    };
    let max_slots = ((end.saturating_sub(table_host)) / 32).min(256);
    if max_slots == 0 {
        return;
    }
    // Check if slot 0..3 looks like a descriptor table before scanning.
    let is_table = (0..max_slots.min(4))
        .any(|i| crate::descriptor::view(table_host + i * 32).is_some());
    dump_table(table_host, end);
    if !is_table {
        return;
    }
    for i in 0..max_slots {
        let slot_addr = table_host + i * 32;
        // SAFETY: `slot_addr..slot_addr + 32 <= end`, checked above.
        let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
        if words[0] != 0x4549_5676 {
            if words == [0; 3] {
                continue;
            }
            // Stop at the first non-zero non-descriptor slot so a small table
            // never walks into adjacent floats or guest objects.
            break;
        }
        super::stamp::stamp_slot_with(slot_addr, Some(words));
    }
}

/// Stamps one 32-byte descriptor slot (see [`stamp_table_slots`]).
pub(crate) use super::stamp::stamp_slot;

/// One line per distinct table (the first 24): its first four slots, which
/// are view records, and what each constant-buffer view holds -- the values
/// a blit pass multiplies by, read when the root argument is set.
fn dump_table(table_host: u64, readable_end: u64) {
    if table_host.saturating_add(128) > readable_end {
        return;
    }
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
    // SAFETY: `table_host + 128 <= readable_end` was checked above.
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
            Some(crate::descriptor::View::Constant(buf, size))
                if buf >= 0x10000
                    && crate::resource::readable_end(buf)
                        .is_some_and(|end| buf.saturating_add(64) <= end) =>
            {
                let mut cb = [0u8; 64];
                // SAFETY: `buf + 64 <= readable_end` was checked above.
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
    let (roots, consts) = with_tables(|t| {
        let roots = t.last[0];
        let consts = snapshot_constants(t, 0, 0, &roots);
        (roots, consts)
    });
    publish_graphics(&roots, &consts)
}

/// [`publish`] for `list` and `compute` root arguments.
pub(crate) fn publish_for(list: super::This, compute: bool) -> u32 {
    let w = which(compute);
    let (roots, consts) = with_tables(|t| {
        let roots = t
            .lists
            .get(&(list as usize))
            .map(|l| l[w])
            .unwrap_or([Root::None; SLOTS]);
        t.last[w] = roots;
        let consts = snapshot_constants(t, list as usize, w, &roots);
        (roots, consts)
    });
    let at = if compute {
        let at = victory_vulkan::pipeline::write_compute_parameters(&device_words(&roots, &consts));
        COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
        at
    } else {
        publish_graphics(&roots, &consts)
    };
    with_tables(|t| {
        t.offsets
            .entry(list as usize)
            .or_insert([None, None])[w] = Some(at);
    });
    at
}

fn publish_graphics(roots: &[Root; SLOTS], consts: &ConstantSnapshot) -> u32 {
    {
        use std::sync::atomic::{AtomicU64, Ordering as O};
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, O::Relaxed) + 1;
        if n <= 3 || n == 8 || n == 32 {
            let all = collect_roots(roots);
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
            let all = collect_roots(roots);
            tracing::info!(publishes = n, words = ?all, "the block a frame reads");
        }
    }
    let at = victory_vulkan::pipeline::write_parameters(&device_words(roots, consts));
    if let Some((_, words, _)) = consts.iter().find(|(slot, _, _)| *slot == 4) {
        crate::frame_dump::record_root_constants_slot4(at, [words[0], words[1]]);
    } else if let Root::Address(addr) = roots[4] {
        crate::frame_dump::record_root_address_slot4(at, addr);
    }
    at
}

/// The compute root arguments' slice, written by [`publish_compute`]: what a
/// compute bind re-binds its sets at.
static COMPUTE_OFFSET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [`publish`] for the compute root arguments: a slice of its own, so a
/// dispatch reads what `SetComputeRoot*` stated and a draw does not.
#[allow(dead_code)]
pub(crate) fn publish_compute() -> u32 {
    let (roots, consts) = with_tables(|t| {
        let roots = t.last[1];
        let consts = snapshot_constants(t, 0, 1, &roots);
        (roots, consts)
    });
    let at = victory_vulkan::pipeline::write_compute_parameters(&device_words(&roots, &consts));
    COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
    at
}

/// The slice the compute root arguments in force were last written to.
#[allow(dead_code)]
pub(crate) fn compute_offset() -> u32 {
    COMPUTE_OFFSET.load(std::sync::atomic::Ordering::Relaxed)
}

/// The last parameters-ring slice published for `list` at `compute`/`graphics`,
/// falling back to the global offset only if `list` has not published yet.
pub(crate) fn offset_for(list: super::This, compute: bool) -> u32 {
    let found = with_tables(|t| {
        t.offsets
            .get(&(list as usize))
            .and_then(|o| o[which(compute)])
    });
    found.unwrap_or_else(|| {
        if compute {
            COMPUTE_OFFSET.load(std::sync::atomic::Ordering::Relaxed)
        } else {
            victory_vulkan::pipeline::last_parameters_offset()
        }
    })
}

/// The root arguments in force as the device addresses (and packed 32-bit root
/// constants in slots `64..128`) a shader reads.
fn device_words(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
) -> smallvec::SmallVec<[(u32, u64); 16]> {
    let mut words: smallvec::SmallVec<[(u32, u64); 16]> = collect_roots(roots)
        .into_iter()
        .map(|(slot, address)| (slot, content_of(address)))
        .map(|(slot, at)| {
            let imported = crate::resource::import_at(at);
            crate::resource::note_published(slot, at, imported);
            (slot, crate::resource::device_address_of(at))
        })
        .collect();
    pack_constants(consts, &mut words);
    words.extend(super::heap_roots::word());
    words
}

/// Packs inline 32-bit root constants into `u64` slots `64..128` of the
/// parameter slice and writes each slot's starting `u64` index at `block[slot]`.
fn pack_constants(consts: &ConstantSnapshot, out: &mut smallvec::SmallVec<[(u32, u64); 16]>) {
    let mut cursor = CONSTANTS_BASE_SLOT;
    for &(slot, ref words, len) in consts {
        let len = usize::from(len).min(MAX_CONSTANTS);
        let pairs = (len as u32).div_ceil(2);
        if pairs == 0 || cursor + pairs > SLICE_U64_SLOTS {
            continue;
        }
        out.push((slot, u64::from(cursor)));
        for p in 0..pairs as usize {
            let lo = words[p * 2];
            let hi = if p * 2 + 1 < len { words[p * 2 + 1] } else { 0 };
            out.push((cursor + p as u32, u64::from(lo) | (u64::from(hi) << 32)));
        }
        cursor += pairs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_list_roots_are_isolated_and_cleared_on_reset_or_sig_change() {
        let a = 0x1001 as super::super::This;
        let b = 0x1002 as super::super::This;
        set_for(a, false, 0, 0xAAAA_0000, false);
        set_for(b, false, 1, 0xBBBB_0000, false);
        set_for(a, true, 2, 0xCCCC_0000, false);

        with_tables(|t| {
            assert_eq!(t.lists[&(a as usize)][0][0], Root::Address(0xAAAA_0000));
            assert_eq!(t.lists[&(a as usize)][0][1], Root::None);
            assert_eq!(t.lists[&(b as usize)][0][0], Root::None);
            assert_eq!(t.lists[&(b as usize)][0][1], Root::Address(0xBBBB_0000));
        });

        clear_kind(a, false);
        with_tables(|t| {
            assert_eq!(t.lists[&(a as usize)][0][0], Root::None);
            assert_eq!(t.lists[&(a as usize)][1][2], Root::Address(0xCCCC_0000));
            assert_eq!(t.lists[&(b as usize)][0][1], Root::Address(0xBBBB_0000));
        });

        clear_list(a);
        drop_list(b);
        with_tables(|t| {
            assert!(!t.lists.contains_key(&(a as usize)));
            assert!(!t.lists.contains_key(&(b as usize)));
        });
    }

    #[test]
    fn stamp_table_slots_stops_at_non_descriptor_data() {
        // Slot 0: inline constant view; Slot 1: non-descriptor float data;
        // Slot 2: stale VIEW_TAG bytes behind the float data (must not be stamped).
        let mut buf = [[0x55u32; 8]; 4];
        buf[0][0] = 0x4549_5676;
        buf[0][1] = 0x0010_0000;
        buf[0][2] = 0x4001_0000;
        buf[0][7] = super::super::SLOT_MARK;
        buf[1][0] = 0xbf80_0000; // -1.0f
        buf[2][0] = 0x4549_5676;
        buf[2][1] = 0x0020_0000;
        buf[2][2] = 0x4001_0000;
        buf[2][7] = super::super::SLOT_MARK;
        let sentinel = buf[2][4];
        stamp_table_slots(buf.as_ptr() as u64);
        assert_eq!(buf[0][4], 0x0010_0000, "slot 0 stamped");
        assert_eq!(buf[2][4], sentinel, "slot 2 past float data untouched");
    }

    #[test]
    fn same_root_signature_preserves_slot4_constants_and_different_clears() {
        let list = 0x2001 as super::super::This;
        let sig_a = 0xAA00 as super::super::This;
        let sig_b = 0xBB00 as super::super::This;
        clear_list(list);

        // Bind sig_a and set graphics slot-4 inline constants + compute slot-2.
        set_root_signature(list, false, sig_a);
        set_constants_for(list, false, 4, 0, &[0x1000_3493, 0x02d3_ad30]);
        set_for(list, true, 2, 0xCAFE_0000, false);

        // Re-binding the SAME root signature must preserve slot-4 constants.
        set_root_signature(list, false, sig_a);
        with_tables(|t| {
            assert_eq!(t.lists[&(list as usize)][0][4], Root::Constants);
            let &(words, len) = t.constants.get(&(list as usize, 0, 4)).expect("rc4 kept");
            assert_eq!((words[0], words[1], len), (0x1000_3493, 0x02d3_ad30, 2));
        });

        // Binding a DIFFERENT root signature clears graphics slot-4 but keeps compute.
        set_root_signature(list, false, sig_b);
        with_tables(|t| {
            assert_eq!(t.lists[&(list as usize)][0][4], Root::None);
            assert!(!t.constants.contains_key(&(list as usize, 0, 4)));
            assert_eq!(t.lists[&(list as usize)][1][2], Root::Address(0xCAFE_0000));
        });

        drop_list(list);
    }
}
