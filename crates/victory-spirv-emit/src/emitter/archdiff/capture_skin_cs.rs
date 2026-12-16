//! Every `ped_skinning_cs:CS_PedStandardSkinning_*` dispatch of a capture: the two output views the
//! program chooses between (table `+0x300` and `+0x320`, picked by bits 24-25 of its job word) and
//! the job word itself (`s21` = CBV `b7` `+0x34`: output offset in 16-byte units in bits 0-23, the
//! buffer choice in 24-25, the position format in 28-29), with the output range it then writes.
//! The ped mesh programs read the same two buffers as table0 `+0x420` / `+0xa80` by the same bits.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> [ARCHDIFF_SKIN_CS=<hash>] cargo nextest run -p victory-spirv-emit
//! capture_skin_cs --run-ignored all --no-capture`.

use std::fs::File;

use victory_vulkan::capture::Opened;

use super::capture::Captured;
use super::capture_cs::plan;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A stamped view record: `(tag, length, device address)`.
fn view(cap: &mut Captured, at: u64) -> Option<(u32, u32, u64)> {
    let w = words(&cap.bytes_at(at, 32)?);
    Some((w[0], w[3], u64::from(w[4]) | u64::from(w[5]) << 32))
}

/// The address of a constant buffer view named whole in its record (`victory_gpu::descriptor`:
/// `[tag, address low, 1 << 30 | size << 15 | address high]`, 47 address bits).
fn constant_view(cap: &mut Captured, at: u64) -> Option<u64> {
    let w = words(&cap.bytes_at(at, 12)?);
    (w[0] == 0x4549_5676 && w[2] >> 30 == 1).then(|| u64::from(w[1]) | u64::from(w[2] & 0x7fff) << 32)
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE"]
fn capture_skin_cs() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let hash = std::env::var("ARCHDIFF_SKIN_CS").unwrap_or_else(|_| "8df13f178f238e11".into());
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let mut ranges: Vec<(u64, u64, String)> = open
        .meta
        .memory
        .iter()
        .filter_map(|m| Some((m.device_address?, m.len, victory_vulkan::capture::model::memory_section(m.base))))
        .collect();
    ranges.sort();
    let mut jobs = Vec::new();
    for want in 0.. {
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| plan(&mut open, &hash, &hash, want)));
        let Ok((si, list, _)) = found else { break };
        let Some(job) = list.into_iter().next() else { break };
        jobs.push((si, job));
    }
    let mut cap = Captured::new(open, ranges, Vec::new());
    for (si, job) in jobs {
        let (t4, t5) = (job.block[0] & 0xffff_ffff, job.block.get(1).copied().unwrap_or(0) & 0xffff_ffff);
        let a = view(&mut cap, t4 + 0x300);
        let b = view(&mut cap, t4 + 0x320);
        let cbv = constant_view(&mut cap, t5 + 0x100);
        let rec = cbv.and_then(|addr| cap.bytes_at(addr + 0x30, 16)).map(|b| words(&b));
        let Some(rec) = rec else {
            println!("sub {si} cmd {} table4 {t4:#x} +0x300 {a:x?} +0x320 {b:x?} cbv {cbv:x?}: job word not in the capture", job.command);
            continue;
        };
        let (s21, s22) = (rec[1], rec[2]);
        let choice = s21 >> 24 & 3;
        let offset = u64::from(s21 << 4 & 0x0fff_fff0);
        let out = if choice == 0 { a } else { b };
        let device = out.map(|(_, _, addr)| addr + offset);
        println!(
            "sub {si:3} cmd {:4} job {s21:#010x} count {s22:5} choice {choice} offset {offset:#x} -> {} {device:x?} | +0x300 {a:x?} +0x320 {b:x?}",
            job.command,
            if choice == 0 { "+0x300" } else { "+0x320" },
        );
    }
}
