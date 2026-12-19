//! Optional draw-local CBV check. VICTORY_DUMP_IMAGE_CB=1:5 pairs each
//! image dump with the CPU and GPU bytes of root table 1, descriptor 5.
//! VICTORY_DUMP_IMAGE_BUFFER=0:84:8388608 samples up to 8 MiB from a
//! buffer SRV or UAV instead. The last field is a decimal byte limit.
//! VICTORY_DUMP_IMAGE_PRESKIN=1 pairs a pedestrian draw record with the
//! selected skin buffer window. Check the GPU draw word against the CPU
//! word before attributing the window to the draw.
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
    skin: Option<Box<Snapshot>>,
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
    static PRESKIN: OnceLock<bool> = OnceLock::new();
    if !compute && *PRESKIN.get_or_init(|| std::env::var("VICTORY_DUMP_IMAGE_PRESKIN").as_deref() == Ok("1")) {
        let mut draw = capture(this, false, dst, 1, 0, 96, 0)
            .or_else(|| capture(this, false, dst, 1, 0, 0, 0))?;
        let word = u32::from_le_bytes(draw.cpu.get(84..88)?.try_into().ok()?);
        let (slot, start) = skin_window(word);
        draw.skin = capture(this, false, draw.end().next_multiple_of(16), 0, slot * 32, 1 << 20, start).map(Box::new);
        return Some(draw);
    }
    static AT: OnceLock<Option<(u32, u64, u64)>> = OnceLock::new();
    let (root, offset, limit) = (*AT.get_or_init(|| {
        if let Ok(s) = std::env::var("VICTORY_DUMP_IMAGE_BUFFER") {
            return buffer_location(&s);
        }
        let (r, o) = location(&std::env::var("VICTORY_DUMP_IMAGE_CB").ok()?)?;
        Some((r, o, 0))
    }))?;
    capture(this, compute, dst, root, offset, limit, 0)
}

// ped_mesh_common: bits 24-25 select the view, low 24 bits count 16-byte units.
fn skin_window(word: u32) -> (u64, u64) {
    (if word & 0x0300_0000 == 0 { 33 } else { 84 }, u64::from(word & 0x00ff_ffff) << 4)
}

fn capture(this: This, compute: bool, dst: u64, root: u32, offset: u64, limit: u64, start: u64) -> Option<Snapshot> {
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
            (host?, full?.min(stamped).checked_sub(start)?.min(limit))
        }
        _ => return None,
    };
    let device = u64::from(w[4]) | u64::from(w[5]) << 32;
    if size == 0 || device == 0 || crate::resource::device_address_of(host) != device {
        return None;
    }
    let host = host.checked_add(start)?;
    if start != 0 && crate::resource::device_address_of(host) != device.checked_add(start)? {
        return None;
    }
    let (buffer, offset, room) = crate::resource::device_span(host)?;
    if room < size || !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
        return None;
    }
    let cpu = crate::framecap::collect::read_own(host, size)?;
    Some(Snapshot { source: handles::buffer(buffer), offset, dst, host, cpu, skin: None })
}

impl Snapshot {
    /// Where the snapshot's first byte is in the staging buffer.
    pub(super) fn start(&self) -> u64 {
        self.dst
    }

    pub(super) fn end(&self) -> u64 {
        self.skin.as_ref().map_or(self.dst + self.cpu.len() as u64, |skin| skin.end())
    }

    pub(super) fn copies(&self, buffer: handles::Buffer) -> impl Iterator<Item = Command> + '_ {
        std::iter::once(self.copy(buffer)).chain(self.skin.iter().map(move |skin| skin.copy(buffer)))
    }

    fn copy(&self, buffer: handles::Buffer) -> Command {
        Command::CopyMemory(MemoryCopy {
            src: self.source, src_offset: self.offset,
            dst: buffer, dst_offset: self.dst, size: self.cpu.len() as u64, note: 0,
        })
    }

    /// `bytes` start `base` bytes into the staging buffer (the region from [`Snapshot::start`] on).
    pub(super) fn write(&self, dir: &Path, seq: usize, base: u64, bytes: &[u8]) -> String {
        let mut note = self.save(dir, seq, base, bytes, "");
        if let Some(skin) = &self.skin {
            note.push_str(&skin.save(dir, seq, base, bytes, "skin-"));
            note.push_str(&skin_report(&self.cpu, self.gpu(base, bytes), skin.gpu(base, bytes)));
        }
        note
    }

    fn gpu<'a>(&self, base: u64, bytes: &'a [u8]) -> &'a [u8] {
        &bytes[(self.dst - base) as usize..][..self.cpu.len()]
    }

    fn save(&self, dir: &Path, seq: usize, base: u64, bytes: &[u8], prefix: &str) -> String {
        let gpu = self.gpu(base, bytes);
        let first = self.cpu.iter().zip(gpu).position(|(a, b)| a != b);
        let path = dir.join("constants");
        let save = || -> std::io::Result<()> {
            std::fs::create_dir_all(&path)?;
            std::fs::write(path.join(format!("{seq:03}-{prefix}cpu.bin")), &self.cpu)?;
            std::fs::write(path.join(format!("{seq:03}-{prefix}gpu.bin")), gpu)
        };
        if let Err(why) = save() {
            tracing::warn!(%why, "constant buffer snapshot failed");
        }
        format!("{prefix}CB {seq:03} host={:#x} bytes={} first_change={first:?}\n", self.host, gpu.len())
    }
}

// A stale selector or a reused header invalidates position statistics. Only the
// high precision format stores three floats. Packed positions are not floats.
fn skin_report(cpu: &[u8], gpu: &[u8], skin: &[u8]) -> String {
    let selector = |draw: &[u8]| u32::from_le_bytes(draw[84..88].try_into().unwrap());
    let (a, b) = (selector(cpu), selector(gpu));
    let (slot, offset) = skin_window(a);
    let tag = format!("preskin slot={slot} offset={offset:#x} cpu={a:#010x} gpu={b:#010x}");
    if a != b {
        return format!("{tag} selector changed, window unverified\n");
    }
    if skin.len() < 32 || skin[4..8] != 0xdead_beefu32.to_le_bytes() {
        return format!("{tag} missing allocation header\n");
    }
    let count = u32::from_le_bytes(skin[..4].try_into().unwrap());
    if b & 0x2000_0000 == 0 {
        return format!("{tag} count={count} packed\n");
    }
    let mut extreme = 0;
    let mut first = None;
    let mut checked = 0;
    for (i, xyz) in skin[32..].chunks_exact(12).take(count as usize).enumerate() {
        checked += 1;
        if xyz == [0xff; 12] {
            continue;
        }
        if xyz.chunks_exact(4).any(|w| {
            let f = f32::from_le_bytes(w.try_into().unwrap());
            !f.is_finite() || f.abs() > 512.0
        }) {
            extreme += 1;
            first.get_or_insert(i);
        }
    }
    format!("{tag} count={count} checked={checked} extreme={extreme} first={first:?}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_report_checks_selector_header_and_kill_sentinel() {
        let mut draw = [0; 88];
        draw[84..].copy_from_slice(&0x6102_4a72u32.to_le_bytes());
        let mut skin = [0; 56];
        skin[..4].copy_from_slice(&2u32.to_le_bytes());
        assert!(skin_report(&draw, &draw, &skin).contains("missing allocation"));
        skin[4..8].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        skin[32..44].fill(0xff);
        skin[44..48].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(skin_report(&draw, &draw, &skin).contains("checked=2 extreme=1 first=Some(1)"));
        assert!(skin_report(&draw, &[0; 88], &skin).contains("selector changed"));
    }

    #[test]
    fn skin_view_and_offset_exclude_position_format_and_history_flags() {
        assert_eq!(skin_window(0x6102_4a72), (84, 0x24a720));
        assert_eq!(skin_window(0x60ff_ffff), (33, 0x0fff_fff0));
        assert_eq!(skin_window(0x1200_0000), (84, 0));
    }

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
