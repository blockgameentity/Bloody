//! One title instance record (`D3D12_RAYTRACING_INSTANCE_DESC`, 64 bytes)
//! made Vulkan's on the CPU: the reference for [`super::INSTANCES`].

/// What [`patch_instance`] did to one instance record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instance {
    /// It names no bottom level (address 0): left so.
    Empty,
    /// Its bottom level's title address became the host structure's.
    Resolved,
    /// No host structure there: mask 0 and no structure. A record with no
    /// structure is inactive and still counted in the instance index.
    Missed,
    /// A transform Vulkan does not take ([`transform_usable`]): identity, mask
    /// 0 and no structure. The console's builder writes a zero inverse for it,
    /// which no ray hits.
    Degenerate,
}

/// Whether `m` (row-major 3x4) is finite and its 3x3 part has a determinant
/// that is a normal float: Vulkan requires an invertible matrix
/// (`VUID-VkTransformMatrixKHR-matrix-03799`).
pub fn transform_usable(m: &[f32; 12]) -> bool {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    m.iter().all(|v| v.is_finite()) && det.is_normal()
}

/// Rewrites `record` in place: the flags byte cut to the four API flags and
/// the bottom level's title address (+56) replaced by `host(title)`, the
/// device address of the host structure built there.
pub fn patch_instance(record: &mut [u8; 64], host: impl Fn(u64) -> Option<u64>) -> Instance {
    let word = |r: &[u8; 64], i: usize| u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap());
    let flags = word(record, 13) & 0x0fff_ffff;
    record[52..56].copy_from_slice(&flags.to_le_bytes());
    let title = u64::from_le_bytes(record[56..64].try_into().unwrap());
    let matrix: [f32; 12] = std::array::from_fn(|i| f32::from_bits(word(record, i)));
    let usable = transform_usable(&matrix);
    let address = (usable && title != 0).then(|| host(title)).flatten();
    let outcome = match address {
        _ if !usable => Instance::Degenerate,
        Some(_) => Instance::Resolved,
        None if title == 0 => Instance::Empty,
        None => Instance::Missed,
    };
    if !usable {
        for (i, v) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
            record[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    if matches!(outcome, Instance::Missed | Instance::Degenerate) {
        record[51] = 0;
    }
    record[56..64].copy_from_slice(&address.unwrap_or(0).to_le_bytes());
    outcome
}

/// Words of the block [`super::INSTANCES`] counts into: the record count,
/// written by the first invocation (proof that the dispatch ran), missed,
/// degenerate, empty, one claim word per kept address, then the addresses.
/// The host zeroes it before the submission. Resolved is the rest, so a top
/// level with every instance in place makes no atomic.
pub const STATS_WORDS: usize = 4 + MISSED_KEPT * 3;

/// Distinct missed addresses kept per top level.
pub const MISSED_KEPT: usize = 8;

/// The block after the pass.
#[derive(Debug, PartialEq, Eq)]
pub struct InstanceStats {
    pub resolved: u32,
    pub missed: u32,
    pub degenerate: u32,
    pub empty: u32,
    /// Distinct title addresses of missed instances, at most [`MISSED_KEPT`].
    pub addresses: Vec<u64>,
}

impl InstanceStats {
    /// `None` if the block is not that of a pass over `count` records.
    pub fn parse(words: &[u32; STATS_WORDS], count: u32) -> Option<InstanceStats> {
        let [seen, missed, degenerate, empty] = [words[0], words[1], words[2], words[3]];
        let others = missed.checked_add(degenerate)?.checked_add(empty)?;
        let resolved = count.checked_sub(others)?;
        let addresses = (0..MISSED_KEPT)
            .filter(|&k| words[4 + k] != 0)
            .map(|k| {
                let at = 4 + MISSED_KEPT + 2 * k;
                u64::from(words[at]) | u64::from(words[at + 1]) << 32
            })
            .collect();
        (seen == count).then_some(InstanceStats { resolved, missed, degenerate, empty, addresses })
    }
}
