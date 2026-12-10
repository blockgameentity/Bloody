//! Indirect argument records in a capture: where a command reads them, how
//! long they are, and whether a record is one a replay may hand the GPU.
//!
//! The title writes many of them from the CPU into a transient ring just before
//! it submits; the capture reads title memory after the frame, when the ring
//! holds other data (`wcap-2` submission 68: 21 of 34 indexed draws read float
//! bit patterns, `indexCount` 1.2e9, a GPU hang). The capture keeps the bytes
//! as they were at submission ([`super::model::HostArgs`]); a replay restores
//! them, and refuses any record that is still [`absurd`].

use super::cmd::CmdRec;

/// What an indirect record feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `VkDrawIndirectCommand`: vertex count, instances, first vertex, first instance.
    Draw,
    /// `VkDrawIndexedIndirectCommand`: index count, instances, first index, vertex offset, first instance.
    DrawIndexed,
    /// `VkDrawMeshTasksIndirectCommandEXT` / `VkDispatchIndirectCommand`: three group counts.
    Groups,
}

impl Kind {
    /// Bytes of one record (the stride the backend draws with).
    pub fn stride(self) -> u64 {
        match self {
            Kind::Draw => 16,
            Kind::DrawIndexed => 20,
            Kind::Groups => 12,
        }
    }

    /// The kind a stride names.
    pub fn from_stride(stride: u32) -> Option<Kind> {
        [Kind::Draw, Kind::DrawIndexed, Kind::Groups].into_iter().find(|k| k.stride() == u64::from(stride))
    }
}

/// Most vertices or indices one record may draw before a replay calls it garbage.
pub const MAX_COUNT: u32 = 1 << 24;
/// Most instances one record may draw.
pub const MAX_INSTANCES: u32 = 1 << 20;
/// Most `count x instances` one record may draw.
pub const MAX_WORK: u64 = 1 << 30;
/// Most workgroups along one axis (mesh tasks and dispatches; the live path clamps these on the GPU too).
pub const MAX_GROUPS: u32 = 1 << 16;
/// Most workgroups one record may launch in all (`x * y * z`): `wcap-6` submission 81 read
/// `[40, 63345, 63346]` and `[62613, 62614, 62615]` (memory reused after the producer, every
/// axis under [`MAX_GROUPS`]) and ran past the replay's stream bound.
pub const MAX_GROUP_WORK: u64 = 1 << 24;

/// `(kind, buffer, offset, records)` of a command that reads indirect records from a fixed count
/// (the `*Count` forms read up to `max_count`; their count word is not checked here).
pub fn of(rec: &CmdRec) -> Option<(Kind, u64, u64, u32)> {
    Some(match rec {
        CmdRec::DrawIndirect { buffer, offset, count, indexed } => {
            (if *indexed { Kind::DrawIndexed } else { Kind::Draw }, *buffer, *offset, *count)
        }
        CmdRec::DrawIndirectCount { buffer, offset, max_count, indexed, .. } => {
            (if *indexed { Kind::DrawIndexed } else { Kind::Draw }, *buffer, *offset, *max_count)
        }
        CmdRec::DrawMeshTasksIndirect { buffer, offset, count } => (Kind::Groups, *buffer, *offset, *count),
        CmdRec::DrawMeshTasksIndirectCount { buffer, offset, max_count, .. } => (Kind::Groups, *buffer, *offset, *max_count),
        CmdRec::DispatchIndirect { buffer, offset } => (Kind::Groups, *buffer, *offset, 1),
        _ => return None,
    })
}

fn words(record: &[u8]) -> impl Iterator<Item = u32> + '_ {
    record.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
}

/// Whether one record would make the GPU do absurd work (or is too short to be one).
pub fn absurd(kind: Kind, record: &[u8]) -> bool {
    if (record.len() as u64) < kind.stride() {
        return true;
    }
    let w: Vec<u32> = words(&record[..kind.stride() as usize]).collect();
    match kind {
        Kind::Draw | Kind::DrawIndexed => {
            let (count, instances) = (w[0], w[1]);
            count > MAX_COUNT || instances > MAX_INSTANCES || u64::from(count) * u64::from(instances) > MAX_WORK
        }
        Kind::Groups => {
            w.iter().any(|g| *g > MAX_GROUPS) || w.iter().map(|&g| u64::from(g)).product::<u64>() > MAX_GROUP_WORK
        }
    }
}

/// Whether any of the `bytes.len() / stride` records is [`absurd`].
pub fn any_absurd(kind: Kind, bytes: &[u8]) -> bool {
    bytes.is_empty() || bytes.chunks(kind.stride() as usize).any(|r| absurd(kind, r))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The records `wcap-2` submission 68 read from memory after the frame, and sane ones.
    #[test]
    fn the_hang_records_are_absurd_and_real_draws_are_not() {
        for bad in [
            [1_217_943_553, 1_097_859_072, 1_155_825_041, 1_124_702_082, 1_078_750_740],
            [114_753_440; 5],
            [46_895, 939_725_423, 1_036_831_949, 1_006_632_960, 1_006_632_960],
            [3_211_574_842, 841_113_133, 3_289_256_716, 3_192_604_531, 3_200_057_228],
        ] {
            assert!(absurd(Kind::DrawIndexed, &rec(&bad)), "{bad:?}");
        }
        for good in [[32_767, 0, 0, 0, 0], [1, 1, 0, 0, 1], [108, 0, 0, 0, 0], [36, 4096, 120, 0, 0], [0; 5]] {
            assert!(!absurd(Kind::DrawIndexed, &rec(&good)), "{good:?}");
        }
        assert!(absurd(Kind::Groups, &rec(&[1, 1 << 20, 1])));
        assert!(!absurd(Kind::Groups, &rec(&[16, 1, 1])));
        assert!(absurd(Kind::Groups, &rec(&[40, 63_345, 63_346])), "wcap-6 81#78: every axis small, the product not");
        assert!(absurd(Kind::Groups, &rec(&[62_613, 62_614, 62_615])), "wcap-6 81#86");
        assert!(!absurd(Kind::Groups, &rec(&[65_535, 1, 1])));
        assert!(!absurd(Kind::Groups, &rec(&[480, 270, 1])), "a 4K screen in 8x8 groups");
        assert!(!absurd(Kind::Groups, &rec(&[0, 63_345, 63_346])), "an empty dispatch");
        assert!(absurd(Kind::Draw, &rec(&[3, 1, 0])), "short");
    }

    #[test]
    fn commands_name_their_records() {
        let d = CmdRec::DrawIndirect { buffer: 7, offset: 40, count: 3, indexed: true };
        assert_eq!(of(&d), Some((Kind::DrawIndexed, 7, 40, 3)));
        let two = [rec(&[3, 1, 0, 0, 0]), rec(&[1 << 25, 1, 0, 0, 0])].concat();
        assert!(any_absurd(Kind::DrawIndexed, &two), "one bad record in a run is enough");
        assert!(!any_absurd(Kind::DrawIndexed, &two[..20]));
        assert_eq!(of(&CmdRec::Dispatch { x: 1, y: 1, z: 1 }), None);
    }
}
