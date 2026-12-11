//! The buffer descriptors a tile-classifier dispatch sees, as stamped at that
//! dispatch (`VICTORY_ARGS_SNAPSHOT=1`).
//!
//! `buffer_atomic_add` in `CS_MaterialTilesInitial` goes through a buffer
//! descriptor in one of the dispatch's root tables. This logs each slot of
//! each table that holds an unordered or raw buffer view: the descriptor's
//! first dwords, the resource's device address and the (Vulkan buffer,
//! offset) the address maps to, so it can be compared with where the draws
//! read their arguments (the `args snapshot` lines' `buf=`/`host=`).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::View;

/// Labels whose dispatches are traced.
const TRACED: [&str; 2] = ["CS_MaterialTilesInitial", "CS_ResetMaterialTilesIndirectArgs"];

/// Dispatches traced at most.
const MAX_TRACED: u64 = 24;

static TRACED_N: AtomicU64 = AtomicU64::new(0);

/// One slot's line.
pub(crate) fn format_slot(
    table: u64,
    slot: u64,
    kind: &str,
    words: Option<[u32; 4]>,
    device: Option<u64>,
    span: Option<(u64, u64, u64)>,
) -> String {
    let mut out = format!("  table {table:#x} slot {slot} {kind}");
    if let Some(w) = words {
        let _ = write!(out, " words=[{:#x},{:#x},{:#x},{:#x}]", w[0], w[1], w[2], w[3]);
    }
    if let Some(d) = device {
        let _ = write!(out, " addr={d:#x}");
    }
    match span {
        Some((buf, off, room)) => {
            let _ = write!(out, " -> buf={buf:#x}+{off:#x} room={room:#x}");
        }
        None => out.push_str(" -> unmapped"),
    }
    out
}

/// `VICTORY_ARGS_WATCH=0xVA,..`: title addresses to find writers of.
pub(crate) fn watched() -> &'static [u64] {
    static W: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    W.get_or_init(|| parse_watch(&std::env::var("VICTORY_ARGS_WATCH").unwrap_or_default()))
}

/// The addresses of `0xADDR,0xADDR` (hex, `0x` optional).
pub(crate) fn parse_watch(raw: &str) -> Vec<u64> {
    raw.split(',')
        .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .collect()
}

/// Whether a buffer view of `size` bytes at `base` holds `va`.
pub(crate) fn covers(base: u64, size: u64, va: u64) -> bool {
    va >= base && va - base < size.max(1)
}

/// Logs every table view of this dispatch that holds a watched address.
fn watch(label: &str, params: &[(u32, u64)]) {
    static N: AtomicU64 = AtomicU64::new(0);
    if watched().is_empty() || N.load(Relaxed) >= 600 {
        return;
    }
    for &(root, table) in params {
        let Some(end) = crate::resource::readable_end(table) else { continue };
        for slot in 0..(end.saturating_sub(table) / 32).min(16) {
            let at = table + slot * 32;
            let Some(view) = crate::descriptor::view(at) else { continue };
            let (kind, r) = match view {
                View::Unordered(r, _, _) => ("uav", r),
                View::Shader(r, _) => ("srv", r),
                _ => continue,
            };
            let Some((data, size)) = crate::resource::buffer_bytes(r as _) else { continue };
            for &va in watched() {
                if covers(data as u64, size, va) {
                    N.fetch_add(1, Relaxed);
                    tracing::info!(
                        "args watch: {label} frame={} root {root} slot {slot} {kind} holds {va:#x} (view {:#x}+{size:#x})",
                        crate::frame::current(),
                        data as u64
                    );
                }
            }
        }
    }
}

/// Logs the tables of this compute dispatch when its shader is traced.
pub(crate) fn dispatch(label: &str, params: &[(u32, u64)]) {
    if !super::enabled() {
        return;
    }
    watch(label, params);
    if !TRACED.iter().any(|t| label.contains(t)) {
        return;
    }
    if TRACED_N.fetch_add(1, Relaxed) >= MAX_TRACED {
        return;
    }
    let mut out = format!("args trace: dispatch of {label} frame={}", crate::frame::current());
    for &(root, table) in params {
        let Some(end) = crate::resource::readable_end(table) else { continue };
        for slot in 0..(end.saturating_sub(table) / 32).min(16) {
            let at = table + slot * 32;
            let Some(view) = crate::descriptor::view(at) else { continue };
            let (kind, device) = match view {
                View::Unordered(r, _, _) => ("uav", crate::resource::buffer_address(r as _)),
                View::Shader(r, _) => ("srv", crate::resource::buffer_address(r as _)),
                View::Constant(a, _) => ("cbv", Some(a)),
                View::Placed(..) => ("placed", None),
                _ => continue,
            };
            let words = crate::resource::readable_end(at)
                .filter(|e| at + 16 <= *e)
                // SAFETY: 16 readable bytes.
                .map(|_| unsafe { (at as *const [u32; 4]).read_unaligned() });
            let span = device.and_then(crate::resource::device_span);
            let _ = write!(out, "\n  root {root}{}", format_slot(table, slot, kind, words, device, span));
        }
    }
    tracing::info!("{out}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_addresses_parse_and_match_by_range() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse_watch("0xf34dab40e0, f37768ffc0,zz"), vec![0xf3_4dab_40e0, 0xf3_7768_ffc0]);
        assert!(covers(0x1000, 0x40, 0x103f));
        assert!(!covers(0x1000, 0x40, 0x1040));
        assert!(!covers(0x1000, 0x40, 0xfff));
    }

    #[test]
    fn a_slot_line_names_the_descriptor_and_where_it_maps() {
        let _serial = crate::test_serial::lock();
        let line = format_slot(0xf000, 3, "uav", Some([1, 2, 3, 4]), Some(0x5_0000), Some((0x77, 0x40, 0x100)));
        assert_eq!(
            line,
            "  table 0xf000 slot 3 uav words=[0x1,0x2,0x3,0x4] addr=0x50000 -> buf=0x77+0x40 room=0x100"
        );
        assert!(format_slot(0, 0, "cbv", None, None, None).ends_with(" cbv -> unmapped"));
    }
}
