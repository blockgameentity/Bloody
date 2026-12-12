//! Why a captured run read an address the capture does not hold: which GPU import it falls in
//! (`meta.guard_imports`, unmerged `(device address, length)`), whether the guard table admitted
//! it, and the title address the nearest captured window of the same import implies for it.
//!
//! `ARCHDIFF_CAPTURE=<vcap> cargo nextest run -p victory-spirv-emit capture_miss_ranges
//! --run-ignored all --no-capture`: per import, how many of its bytes the capture holds.

use std::fs::File;

use victory_vulkan::capture::{Meta, Opened};

use super::capture::Captured;

/// The guard import holding `at`: `(device address, length)`.
fn import_of(meta: &Meta, at: u64) -> Option<(u64, u64)> {
    meta.guard_imports.iter().copied().find(|&(d, l)| (d..d + l).contains(&at))
}

/// Prints the `n` most-missed pages of `cap` with what they are, then forgets them.
pub(super) fn explain(cap: &mut Captured, n: usize) {
    let meta = cap.open.meta.clone();
    let mut pages: Vec<(u64, u64)> = std::mem::take(&mut cap.miss_pages).into_iter().collect();
    if pages.is_empty() {
        return;
    }
    let (mut guarded, mut imported, total) = (0u64, 0u64, pages.len() as u64);
    for &(p, _) in &pages {
        guarded += u64::from(meta.pointer_check_ranges.iter().any(|&(b, s)| (b..b + s).contains(&p)));
        imported += u64::from(import_of(&meta, p).is_some());
    }
    println!("    missed {total} pages: {guarded} inside the guard table, {imported} inside an import");
    pages.sort_by_key(|&(p, c)| (std::cmp::Reverse(c), p));
    for &(p, c) in pages.iter().take(n) {
        let guard = meta.pointer_check_ranges.iter().any(|&(b, s)| (b..b + s).contains(&p));
        let imp = import_of(&meta, p);
        // The captured window of the same import nearest below the page, and the title address it implies.
        let below = imp.and_then(|(d, l)| {
            meta.memory
                .iter()
                .filter(|m| m.device_address.is_some_and(|a| a >= d && a < d + l && a <= p))
                .max_by_key(|m| m.device_address)
        });
        let implied = below.map(|m| m.base + (p - m.device_address.unwrap()));
        let held = implied.and_then(|t| meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&t)));
        let windows = imp.map_or(0, |(d, l)| meta.memory.iter().filter(|m| m.device_address.is_some_and(|a| a >= d && a < d + l)).count());
        println!(
            "    page {p:#x} x{c}: guard {guard}, import {imp:x?} ({windows} windows captured), below {:x?}, implied title {implied:x?} -> {}",
            below.map(|m| (m.device_address.unwrap(), m.len, m.base)),
            match held {
                Some(m) => format!("captured at title {:#x} device {:#x?}", m.base, m.device_address.map(|d| d + implied.unwrap() - m.base)),
                None => "not captured by title address".into(),
            }
        );
    }
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap>"]
fn capture_miss_ranges() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = &open.meta;
    let mut imports = meta.guard_imports.clone();
    imports.sort();
    let (mut all, mut held_all) = (0u64, 0u64);
    for &(d, l) in &imports {
        let mut held: Vec<(u64, u64)> = meta
            .memory
            .iter()
            .filter_map(|m| m.device_address.filter(|&a| a >= d && a < d + l).map(|a| (a, m.len.min(d + l - a))))
            .collect();
        held.sort();
        let (mut sum, mut end) = (0u64, d);
        for (a, n) in &held {
            let from = (*a).max(end);
            if a + n > from {
                sum += a + n - from;
                end = a + n;
            }
        }
        all += l;
        held_all += sum;
        let guard = meta.pointer_check_ranges.iter().any(|&(b, s)| b <= d && d + l <= b + s);
        println!("import {d:#x}+{l:#x} ({} MiB): {} windows, {} MiB captured, guard {guard}", l >> 20, held.len(), sum >> 20);
    }
    // `ARCHDIFF_ADDRS=<hex>,...`: the captured ranges near each address, by device and by title address.
    for a in std::env::var("ARCHDIFF_ADDRS").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let a = u64::from_str_radix(a.trim_start_matches("0x"), 16).expect("hex");
        let near = |x: u64| x.abs_diff(a) < 64 << 20;
        println!("{a:#x}: import {:x?}", import_of(meta, a));
        for m in meta.memory.iter().filter(|m| near(m.base) || near(m.base + m.len) || m.device_address.is_some_and(|d| near(d) || near(d + m.len))) {
            println!("  title {:#x}+{:#x} device {:x?} buffer {:#x}+{:#x}", m.base, m.len, m.device_address, m.buffer, m.buffer_offset);
        }
    }
    if std::env::var_os("ARCHDIFF_LOW_TITLE").is_some() {
        let mut low: Vec<_> = meta.memory.iter().filter(|m| m.base < 1 << 32).map(|m| (m.base, m.len, m.device_address)).collect();
        low.sort();
        for (b, l, d) in low {
            println!("low title {b:#x}+{l:#x} device {d:x?}");
        }
    }
    let outside: u64 = meta.memory.iter().filter(|m| m.device_address.is_some_and(|a| import_of(meta, a).is_none())).map(|m| m.len).sum();
    println!("{} imports, {} MiB; {} MiB of them captured; {} MiB captured outside any guard import", imports.len(), all >> 20, held_all >> 20, outside >> 20);
}

/// Every stamped descriptor slot (`vVIE` tag at +0, device address at +16) in the captured memory
/// and in the root data kept at submission whose device address no captured window holds:
/// a stamp a shader follows to bytes the capture (and possibly the title) no longer shows there.
/// `ARCHDIFF_CAPTURE=<vcap> [ARCHDIFF_STALE=<n printed>]`.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap>"]
fn capture_stale_stamps() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let mut wins: Vec<(u64, u64, u64)> = meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, m.base))).collect();
    wins.sort();
    let held = |d: u64| {
        let i = wins.partition_point(|w| w.0 <= d);
        i > 0 && d < wins[i - 1].0 + wins[i - 1].1
    };
    let show = super::capture_wg::env("ARCHDIFF_STALE", 20) as usize;
    let mut n = [0u64; 4];
    let mut moved = [0usize; 3];
    let addrs: Vec<u64> = std::env::var("ARCHDIFF_ADDRS")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).expect("hex"))
        .collect();
    let mut scan = |n: &mut [u64; 4], what: &str, title: u64, bytes: &[u8]| {
        for (k, s) in bytes.chunks_exact(32).enumerate() {
            if u32::from_le_bytes(s[0..4].try_into().unwrap()) != crate::emitter::memory_guard::VIEW_TAG {
                continue;
            }
            let dev = u64::from_le_bytes(s[16..24].try_into().unwrap());
            let len = u32::from_le_bytes(s[12..16].try_into().unwrap());
            if dev < 0x10000 {
                continue;
            }
            n[0] += 1;
            // `ARCHDIFF_ADDRS`: the slots whose buffer holds one of these addresses.
            for a in &addrs {
                if (dev..dev + u64::from(len).max(1)).contains(a) {
                    println!("  {a:#x} is in the {what} slot at title {:#x}: words {:x?} (device {dev:#x}, len {len:#x}, head held {})", title + 32 * k as u64, s.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>(), held(dev));
                }
            }
            if held(dev) && (len == 0 || held(dev + u64::from(len) - 1)) {
                continue;
            }
            let imp = import_of(&meta, dev);
            if imp.is_some() {
                n[1] += 1
            } else {
                n[2] += 1
            }
            // A buffer record (`words[2]` bit 31) names its title address in words 1-2: a live window
            // there at another device address is a stamp left behind by an import that moved.
            let w2 = u32::from_le_bytes(s[8..12].try_into().unwrap());
            if w2 & 0x8000_0000 != 0 {
                let va = u64::from(u32::from_le_bytes(s[4..8].try_into().unwrap())) | (u64::from(w2 & 0x7fff_ffff) << 32);
                if let Some(live) = meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&va)).and_then(|m| Some(m.device_address? + va - m.base)) {
                    moved[usize::from(what == "memory")] += 1;
                    if moved[2] < 8 {
                        moved[2] += 1;
                        println!("  moved: {what} slot at title {:#x} names title {va:#x}, stamped {dev:#x}, live window at {live:#x}", title + 32 * k as u64);
                    }
                }
            }
            if (n[3] as usize) < show && (len != 0 || std::env::var_os("ARCHDIFF_STALE_TEX").is_some()) {
                n[3] += 1;
                println!("  {what} slot at title {:#x}: device {dev:#x} len {len:#x} import {imp:x?} head held {}", title + 32 * k as u64, held(dev));
            }
        }
    };
    let kept = open.blob(&meta.host_data_section).unwrap_or_default();
    for h in &meta.host_data {
        if let Some(b) = kept.get(h.at as usize..(h.at + h.len) as usize) {
            scan(&mut n, "kept", h.title, b);
        }
    }
    println!("kept at submission: {} stamped slots, {} name bytes inside an import but outside every captured window, {} outside every import", n[0], n[1], n[2]);
    for m in &meta.memory {
        let Ok(b) = open.blob(&m.section) else { continue };
        scan(&mut n, "memory", m.base, &b);
    }
    println!("with the memory read after the frame: {} stamped slots, {} inside an import but outside the windows, {} outside every import", n[0], n[1], n[2]);
    println!("stale buffer stamps whose title address has a live window elsewhere (an import that moved): {} kept, {} after the frame", moved[0], moved[1]);
}
