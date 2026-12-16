//! Optional draw-local CBV check. VICTORY_DUMP_IMAGE_CB=1:5 pairs each
//! image dump with the CPU and GPU bytes of root table 1, descriptor 5.
//! VICTORY_DUMP_IMAGE_BUFFER=0:84:8388608 samples up to 8 MiB from a
//! buffer SRV or UAV instead. The last field is a decimal byte limit.
//! Post-frame memory may already have been reused for a different list.

use super::{Command, MemoryCopy, This, handles};
use std::path::Path;
use std::sync::OnceLock;

pub(super) struct Snapshot {
    source: handles::Buffer,
    offset: u64,
    dst: u64,
    host: u64,
    cpu: Vec<u8>,
}

fn location(s: &str) -> Option<(u32, u64)> {
    let (root, slot) = s.split_once(':')?;
    let slot = slot.parse::<u64>().ok()?;
    (slot < super::MAX_TABLE_SLOTS).then_some((root.parse().ok()?, slot * 32))
}

fn buffer_location(s: &str) -> Option<(u32, u64, u64)> {
    let (at, limit) = s.rsplit_once(':')?;
    let (root, offset) = location(at)?;
    let limit = limit.parse::<u64>().ok()?;
    (limit > 0 && limit <= 64 << 20 && limit.is_multiple_of(4)).then_some((root, offset, limit))
}

pub(super) fn snapshot(this: This, compute: bool, dst: u64) -> Option<Snapshot> {
    static AT: OnceLock<Option<(u32, u64, u64)>> = OnceLock::new();
    let (root, offset, limit) = (*AT.get_or_init(|| {
        if let Ok(s) = std::env::var("VICTORY_DUMP_IMAGE_BUFFER") {
            return buffer_location(&s);
        }
        let (r, o) = location(&std::env::var("VICTORY_DUMP_IMAGE_CB").ok()?)?;
        Some((r, o, 0))
    }))?;
    let (_, table) = crate::list::roots::parameters_in(this, compute)
        .into_iter().find(|&(n, _)| n == root)?;
    let at = table.checked_add(offset)?;
    let w = super::record_words(at)?;
    use crate::descriptor::View;
    let view = crate::descriptor::view_of_record([w[0], w[1], w[2]])?;
    let stamped = u64::from(w[3]);
    let (host, size) = match view {
        View::Constant(host, size) if limit == 0 && size <= 65536 && size == w[3] => (host, stamped),
        View::Placed(_, [1, ..], [_, 1, ..]) | View::Shader(_, _) | View::Unordered(..) if limit > 0 => {
            let (host, full) = crate::frame_dump::host_and_full(Some(view));
            (host?, full?.min(stamped).min(limit))
        }
        _ => return None,
    };
    let device = u64::from(w[4]) | u64::from(w[5]) << 32;
    if size == 0 || device == 0 || crate::resource::device_address_of(host) != device {
        return None;
    }
    let (buffer, offset, room) = crate::resource::device_span(host)?;
    if room < size || !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
        return None;
    }
    let cpu = crate::framecap::collect::read_own(host, size)?;
    Some(Snapshot { source: handles::buffer(buffer), offset, dst, host, cpu })
}

impl Snapshot {
    pub(super) fn end(&self) -> u64 {
        self.dst + self.cpu.len() as u64
    }

    pub(super) fn copy(&self, buffer: handles::Buffer) -> Command {
        Command::CopyMemory(MemoryCopy {
            src: self.source, src_offset: self.offset,
            dst: buffer, dst_offset: self.dst, size: self.cpu.len() as u64, note: 0,
        })
    }

    pub(super) fn write(&self, dir: &Path, seq: usize, bytes: &[u8]) -> String {
        let gpu = &bytes[self.dst as usize..self.end() as usize];
        let first = self.cpu.iter().zip(gpu).position(|(a, b)| a != b);
        let path = dir.join("constants");
        let save = || -> std::io::Result<()> {
            std::fs::create_dir_all(&path)?;
            std::fs::write(path.join(format!("{seq:03}-cpu.bin")), &self.cpu)?;
            std::fs::write(path.join(format!("{seq:03}-gpu.bin")), gpu)
        };
        if let Err(why) = save() {
            tracing::warn!(%why, "constant buffer snapshot failed");
        }
        format!("CB {seq:03} host={:#x} bytes={} first_change={first:?}\n", self.host, gpu.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_snapshots_require_a_bounded_aligned_size() {
        assert_eq!(buffer_location("0:84:8388608"), Some((0, 0xa80, 8388608)));
        for bad in ["0:84", "0:256:4", "0:84:0", "0:84:7", "0:84:67108868"] {
            assert_eq!(buffer_location(bad), None);
        }
    }

    #[test]
    fn cb_location_is_a_bounded_descriptor_index() {
        assert_eq!(location("1:5"), Some((1, 0xa0)));
        assert_eq!(location("1:256"), None);
        assert_eq!(location("1:-1"), None);
        assert_eq!(location("1:5:0"), None);
    }
}
