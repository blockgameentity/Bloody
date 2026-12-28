//! Extended range-table clamp encoding (`VICTORY_CLAMP_BIG_TABLE`):
//! packs arbitrary numbers of ranges and mixed `Mesh`/`Dispatch`/`Draw` batches
//! into one compute dispatch reading an upload-ring table ([`super::big_table_shader`]).

use ash::vk;

use super::table::Addresses;
use super::{Kind, Limits};

/// `uint` words per entry in the device table (`big_table_shader::GLSL`).
pub(crate) const ENTRY_WORDS: usize = 12;
/// Bytes per entry in the device table.
pub(crate) const ENTRY_BYTES: u64 = (ENTRY_WORDS * 4) as u64;
/// Push-constant block size of `big_table_shader::SPIRV`.
pub(crate) const PUSH_BYTES: u32 = 64;
/// Guaranteed `maxComputeWorkGroupCount[0]`.
pub(crate) const MAX_GROUPS: u32 = 65_535;

/// Whether the extended table form is enabled (`VICTORY_CLAMP_BIG_TABLE=0` disables it).
#[inline]
pub(crate) fn enabled() -> bool {
    super::switches::big_table()
}

/// Device limits shared by all entries of a `big_table` dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rules {
    pub(crate) mesh: Limits,
    pub(crate) dispatch: Limits,
    pub(crate) draw_total: u64,
}

/// One clamped range encoded into the device table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EntrySpec {
    pub(crate) kind: Kind,
    pub(crate) src: vk::Buffer,
    pub(crate) src_offset: u64,
    /// Absolute device address of this range's ring destination.
    pub(crate) dst: u64,
    /// Absolute device address of the owning batch's statistics slot.
    pub(crate) stats: u64,
    pub(crate) count: Option<(vk::Buffer, u64)>,
    /// Absolute device address of the clamped count word (0 when uncounted).
    pub(crate) count_dst: u64,
    pub(crate) records: u32,
    pub(crate) words: u32,
}

#[inline]
pub(crate) fn kind_code(kind: Kind) -> u32 {
    match kind {
        Kind::Mesh => 0,
        Kind::Dispatch => 1,
        Kind::Draw => 2,
    }
}

/// Whether `entry` fits in one `big_table` dispatch entry and workgroup count.
#[inline]
pub(crate) fn can_encode(entry: &EntrySpec) -> bool {
    entry.records >= 1
        && entry.records <= 0x00ff_ffff
        && entry.records.div_ceil(64) <= MAX_GROUPS
        && entry.words >= 3
        && entry.words <= 15
}

/// Encodes one 48-byte table entry (`big_table_shader::GLSL` word layout).
pub(crate) fn encode_entry<F: FnMut(vk::Buffer) -> u64>(
    spec: &EntrySpec,
    group_end: u32,
    addr: &mut Addresses<F>,
) -> [u32; ENTRY_WORDS] {
    let src = addr.of(spec.src) + spec.src_offset;
    let (cnt_src, cnt_dst, counted) = match spec.count {
        Some((buf, off)) => (addr.of(buf) + off, spec.count_dst, 1u32 << 31),
        None => (0, 0, 0),
    };
    let meta = spec.records | (spec.words << 24) | (kind_code(spec.kind) << 28) | counted;
    [
        src as u32,
        (src >> 32) as u32,
        spec.dst as u32,
        (spec.dst >> 32) as u32,
        spec.stats as u32,
        (spec.stats >> 32) as u32,
        cnt_src as u32,
        (cnt_src >> 32) as u32,
        cnt_dst as u32,
        (cnt_dst >> 32) as u32,
        meta,
        group_end,
    ]
}

/// Encodes the 64-byte push-constant header for a chunk starting at `table_addr`.
pub(crate) fn encode_push(table_addr: u64, n: u32, rules: &Rules) -> [u8; PUSH_BYTES as usize] {
    let mut b = [0u8; PUSH_BYTES as usize];
    b[0..8].copy_from_slice(&table_addr.to_le_bytes());
    let words = [
        n,
        rules.mesh.axis[0],
        rules.mesh.axis[1],
        rules.mesh.axis[2],
        rules.mesh.total as u32,
        (rules.mesh.total >> 32) as u32,
        rules.dispatch.axis[0],
        rules.dispatch.axis[1],
        rules.dispatch.axis[2],
        rules.dispatch.total as u32,
        (rules.dispatch.total >> 32) as u32,
        rules.draw_total as u32,
        (rules.draw_total >> 32) as u32,
        0,
    ];
    for (i, w) in words.into_iter().enumerate() {
        b[8 + i * 4..12 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    b
}

/// Encodes `entries` into `table_out` and invokes `emit(push, groups)` per chunk
/// (splitting only if cumulative workgroups exceed [`MAX_GROUPS`]). Returns dispatch count.
pub(crate) fn dispatches<F: FnMut(vk::Buffer) -> u64>(
    entries: &[EntrySpec],
    table_base_addr: u64,
    table_out: &mut [u32],
    rules: &Rules,
    addr: &mut Addresses<F>,
    mut emit: impl FnMut(&[u8], u32),
) -> u32 {
    if entries.is_empty() {
        return 0;
    }
    debug_assert!(table_out.len() >= entries.len() * ENTRY_WORDS);
    let mut chunk_start = 0usize;
    let mut chunk_len = 0u32;
    let mut groups = 0u32;
    let mut made = 0u32;
    for (idx, entry) in entries.iter().enumerate() {
        let need = entry.records.div_ceil(64);
        debug_assert!((1..=MAX_GROUPS).contains(&need));
        if chunk_len > 0 && groups.saturating_add(need) > MAX_GROUPS {
            let push = encode_push(
                table_base_addr + chunk_start as u64 * ENTRY_BYTES,
                chunk_len,
                rules,
            );
            emit(&push, groups);
            made += 1;
            chunk_start = idx;
            chunk_len = 0;
            groups = 0;
        }
        groups += need;
        chunk_len += 1;
        let words = encode_entry(entry, groups, addr);
        let off = idx * ENTRY_WORDS;
        table_out[off..off + ENTRY_WORDS].copy_from_slice(&words);
    }
    if chunk_len > 0 {
        let push = encode_push(
            table_base_addr + chunk_start as u64 * ENTRY_BYTES,
            chunk_len,
            rules,
        );
        emit(&push, groups);
        made += 1;
    }
    made
}
