//! The batch headers the `InstanceCulling:CS_*_BatchCull` kernels read, as a capture holds them.
//!
//! A cull kernel finds its batch through a per-wave offset table (`s_buffer_load_dword s91,
//! s[0:3], wave*4`, the table being the SRV at block slot 1 + 0) and reads the header at that
//! offset of the instance buffer (`s[28:31]`, the 174 MB view at slot 0 + 0xac0): `+0` view
//! block offset, `+40` the heap index of the batch's instance data (0 = in the instance buffer
//! itself at `+44`), `+52` a visibility bit mask offset (-1 none), `+60` first instance and
//! `+64` instance count. Which heap slots the batches read decides whether a stale heap stamp
//! (`heap_retire` in `victory-gpu`) can empty them.
//!
//! `ARCHDIFF_CAPTURE=<vcap> ARCHDIFF_TABLE_VA=<title address of an offset table>
//! ARCHDIFF_INST=<device address of the instance buffer> [ARCHDIFF_KEPT=1] [ARCHDIFF_ENTRIES=4096]
//! cargo nextest run -p victory-spirv-emit capture_batch_heads --run-ignored all --no-capture`.
//! `ARCHDIFF_KEPT=1` reads the table as kept at submission (the headers are then usually the
//! next frame's: time skew), otherwise everything is read as it was after the frame.

use std::collections::BTreeMap;
use std::fs::File;

use victory_vulkan::capture::Opened;
use victory_vulkan::capture::model::memory_section;

use super::capture::Captured;
use super::capture_wg::env;
use crate::emitter::sim::mem::Hooks;

fn hex(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE, ARCHDIFF_TABLE_VA and ARCHDIFF_INST"]
fn capture_batch_heads() {
    let (Ok(path), Some(table_va), Some(inst)) = (std::env::var("ARCHDIFF_CAPTURE"), hex("ARCHDIFF_TABLE_VA"), hex("ARCHDIFF_INST")) else {
        return;
    };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let mut ranges: Vec<(u64, u64, String)> =
        meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base)))).collect();
    ranges.sort();
    let Some(win) = meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&table_va)) else {
        println!("title {table_va:#x} is not in a captured range");
        return;
    };
    let table = win.device_address.expect("a device address") + table_va - win.base;
    let inst_len = meta.memory.iter().find(|m| m.device_address == Some(inst)).map_or(0xae0_0000, |m| m.len);
    let mut cap = Captured::new(open, ranges, Vec::new());
    if env("ARCHDIFF_KEPT", 0) != 0 {
        let kept = cap.open.blob(&meta.host_data_section).unwrap_or_default();
        for h in meta.host_data.iter().filter(|h| (h.title..h.title + h.len).contains(&table_va)) {
            let Some(src) = kept.get(h.at as usize..(h.at + h.len) as usize) else { continue };
            for (k, &b) in src.iter().enumerate() {
                cap.pokes.insert(win.device_address.unwrap() + h.title - win.base + k as u64, b);
            }
            println!("table kept at submission {} ({} bytes)", h.submission, h.len);
            break;
        }
    }
    println!("offset table title {table_va:#x} = device {table:#x}; instance buffer {inst:#x} ({inst_len:#x} bytes)");
    let (mut heap_idx, mut sane, mut odd) = (BTreeMap::<u32, (usize, u64)>::new(), 0usize, 0usize);
    let mut seen = std::collections::HashSet::new();
    for e in 0..env("ARCHDIFF_ENTRIES", 4096) as u64 {
        let off = cap.load(table + 4 * e, 4);
        if off == 0 || off >= inst_len || !seen.insert(off) {
            continue;
        }
        let w = |cap: &mut Captured, at: u64| cap.load(inst + off + at, 4) as u32;
        let (idx, data, mask, first, count) = (w(&mut cap, 40), w(&mut cap, 44), w(&mut cap, 52), w(&mut cap, 60), w(&mut cap, 64));
        // A header read across time skew holds floats: a count past a million is not one.
        if count > 1 << 20 || first > 1 << 26 {
            odd += 1;
            if odd <= 4 {
                println!("  entry {e}: offset {off:#x} header looks like other data: idx {idx:#x} first {first:#x} count {count:#x}");
            }
            continue;
        }
        sane += 1;
        let s = heap_idx.entry(idx).or_default();
        s.0 += 1;
        s.1 += u64::from(count);
        if sane <= 8 {
            println!("  entry {e}: offset {off:#x} heap index {idx} data {data:#x} mask {mask:#x} first {first} count {count}");
        }
    }
    println!("{sane} batches with a plausible header, {odd} without; instances by heap index of their data:");
    for (idx, (n, inst)) in &heap_idx {
        println!("  heap[{idx}]: {n} batches, {inst} instances");
    }
    println!("{} reads missed the capture", cap.misses);
}
