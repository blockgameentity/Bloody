//! Guest buffer inspection on `--frame-dump` (`VICTORY_DUMP_BUFFER`).
//!
//! `VICTORY_DUMP_BUFFER=<0xADDR:count[:f32|u32],...>` reads up to `count`
//! dwords from each listed guest address (strictly bounded by `readable_end`)
//! when a frame dump is written and outputs `<out>/buffer-dump.txt`, flagging
//! `NaN` and `Inf` values on `f32` ranges.

use std::fmt::Write;
use std::path::Path;
use std::sync::OnceLock;

const MAX_DWORDS: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DumpFmt {
    U32,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferSpec {
    pub(crate) addr: u64,
    pub(crate) count: usize,
    pub(crate) fmt: DumpFmt,
}

pub(crate) struct BufferSnapshot {
    pub(crate) spec: BufferSpec,
    pub(crate) dwords: Vec<u32>,
}

/// Parses `VICTORY_DUMP_BUFFER` specs (`0xADDR:count[:f32|u32],...`).
pub(crate) fn parse_specs(raw: &str) -> Vec<BufferSpec> {
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mut iter = part.split(':').map(str::trim);
        let Some(addr_str) = iter.next() else {
            continue;
        };
        let Some(count_str) = iter.next() else {
            continue;
        };
        let addr_hex = addr_str
            .strip_prefix("0x")
            .or_else(|| addr_str.strip_prefix("0X"))
            .unwrap_or(addr_str);
        let Ok(addr) = u64::from_str_radix(addr_hex, 16) else {
            continue;
        };
        let Ok(count) = count_str.parse::<usize>() else {
            continue;
        };
        if count == 0 {
            continue;
        }
        let fmt = match iter.next() {
            Some(f) if f.eq_ignore_ascii_case("f32") => DumpFmt::F32,
            _ => DumpFmt::U32,
        };
        out.push(BufferSpec {
            addr,
            count: count.min(MAX_DWORDS),
            fmt,
        });
    }
    out
}

fn configured_specs() -> &'static [BufferSpec] {
    static SPECS: OnceLock<Vec<BufferSpec>> = OnceLock::new();
    SPECS
        .get_or_init(|| {
            std::env::var("VICTORY_DUMP_BUFFER")
                .ok()
                .map_or_else(Vec::new, |raw| parse_specs(&raw))
        })
        .as_slice()
}

/// Formats `snapshots` into human-readable text, flagging `NaN`/`Inf` on `f32`.
pub(crate) fn format_buffer_dump(frame: u64, snapshots: &[BufferSnapshot]) -> String {
    let mut out = format!("frame={frame} buffers={}\n", snapshots.len());
    for snap in snapshots {
        let fmt_label = match snap.spec.fmt {
            DumpFmt::U32 => "u32",
            DumpFmt::F32 => "f32",
        };
        if snap.dwords.is_empty() {
            let _ = writeln!(
                out,
                "addr={:#x} requested={} read=0 fmt={fmt_label} [unreadable]",
                snap.spec.addr, snap.spec.count
            );
            continue;
        }
        let (mut nan_count, mut inf_count) = (0usize, 0usize);
        if snap.spec.fmt == DumpFmt::F32 {
            for &w in &snap.dwords {
                let f = f32::from_bits(w);
                if f.is_nan() {
                    nan_count += 1;
                } else if f.is_infinite() {
                    inf_count += 1;
                }
            }
        }
        let _ = writeln!(
            out,
            "addr={:#x} requested={} read={} fmt={fmt_label} nan={nan_count} inf={inf_count}",
            snap.spec.addr,
            snap.spec.count,
            snap.dwords.len()
        );
        for (i, &w) in snap.dwords.iter().enumerate() {
            let off = i * 4;
            match snap.spec.fmt {
                DumpFmt::U32 => {
                    let _ = writeln!(out, "  +{off:#06x} [{i:4}]: 0x{w:08x} ({w})");
                }
                DumpFmt::F32 => {
                    let f = f32::from_bits(w);
                    let flag = if f.is_nan() {
                        " [NaN]"
                    } else if f == f32::INFINITY {
                        " [+Inf]"
                    } else if f == f32::NEG_INFINITY {
                        " [-Inf]"
                    } else {
                        ""
                    };
                    let _ = writeln!(out, "  +{off:#06x} [{i:4}]: {f:>12.6} (0x{w:08x}){flag}");
                }
            }
        }
    }
    out
}

fn read_spec(spec: BufferSpec) -> BufferSnapshot {
    if spec.addr < 0x10000 {
        return BufferSnapshot {
            spec,
            dwords: Vec::new(),
        };
    }
    let Some(end) = crate::resource::readable_end(spec.addr) else {
        return BufferSnapshot {
            spec,
            dwords: Vec::new(),
        };
    };
    let avail_dwords = (end.saturating_sub(spec.addr) / 4) as usize;
    let take = spec.count.min(avail_dwords);
    let mut dwords = Vec::with_capacity(take);
    for i in 0..take {
        let ptr = (spec.addr + (i as u64) * 4) as *const u32;
        // SAFETY: `spec.addr..spec.addr + take * 4 <= readable_end(spec.addr)`.
        dwords.push(unsafe { ptr.read_unaligned() });
    }
    BufferSnapshot { spec, dwords }
}

/// Dumps configured guest buffers into `<dir>/buffer-dump.txt` when active.
pub(crate) fn dump_on_present(frame: u64, dir: &Path) {
    let specs = configured_specs();
    if specs.is_empty() {
        return;
    }
    let snapshots: Vec<BufferSnapshot> = specs.iter().copied().map(read_spec).collect();
    let text = format_buffer_dump(frame, &snapshots);
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join("buffer-dump.txt"), text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_specs_and_flags_nan_inf_f32() {
        let _serial = crate::test_serial::lock();
        let specs = parse_specs("0x10002000:4:f32,deadbeef:8:u32,bad:x");
        assert_eq!(specs.len(), 2);
        assert_eq!(
            specs[0],
            BufferSpec {
                addr: 0x1000_2000,
                count: 4,
                fmt: DumpFmt::F32
            }
        );
        assert_eq!(
            specs[1],
            BufferSpec {
                addr: 0xdead_beef,
                count: 8,
                fmt: DumpFmt::U32
            }
        );

        let snap = BufferSnapshot {
            spec: specs[0],
            dwords: vec![
                1.5f32.to_bits(),
                f32::NAN.to_bits(),
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
            ],
        };
        let dumped = format_buffer_dump(42, &[snap]);
        assert!(dumped.contains("nan=1 inf=2"));
        assert!(dumped.contains("[NaN]"));
        assert!(dumped.contains("[+Inf]"));
        assert!(dumped.contains("[-Inf]"));
    }
}
