//! `[PROXY AUDIT]`: what the first light-proxy draw of a dumped frame reads.
//!
//! `ps_light_proxy_conservative` (7989d90bd6d04b9c) bins lights into the tile
//! grid with a per-pixel loop over depth slices and, per slice, over the
//! light's clip planes: byte 3 of dword +60 of its light record (the UAV at
//! table offset 0xa0, `s[28:31]` in the program). One such draw took 2 s of
//! GPU time before Xid 109 (`target/loop/world-rel-167-ts`); this prints the
//! records it reads so a wrong buffer or unwritten records show.

use std::collections::HashMap;

use super::{PassRecord, PipelineMeta};

/// Byte offset of the light-record UAV in the program's descriptor table.
const LIGHTS_AT: u64 = 0xa0;
/// Records printed in full, and records whose plane count is listed.
const FULL: usize = 2;
const LISTED: usize = 16;

pub(super) fn audit(
    passes: &[PassRecord],
    root_tables: &rustc_hash::FxHashMap<u64, [u64; 3]>,
    pipes: &HashMap<u64, PipelineMeta>,
) -> String {
    let mut out = String::new();
    let found = passes.iter().flat_map(|p| p.draws.iter()).find_map(|d| {
        let meta = pipes.get(&d.key.pipeline_raw)?;
        let off = d.param_offset?;
        meta.label
            .contains("ps_light_proxy_conservative")
            .then(|| (meta.label.clone(), d.key.count, d.key.instances, root_tables.get(&off).copied()))
    });
    let Some((label, count, instances, tables)) = found else {
        return out;
    };
    out.push_str(&format!("[PROXY AUDIT] {label} {count}x{instances}\n"));
    let Some(tables) = tables else {
        out.push_str("  no root tables recorded for this draw\n");
        return out;
    };
    for (i, &table) in tables.iter().enumerate() {
        if table < 0x10000 {
            continue;
        }
        let slot = table + LIGHTS_AT;
        let Some(raw) = super::preview::read_words(slot, 8) else {
            out.push_str(&format!("  r{i}+{LIGHTS_AT:#x}: UNREADABLE\n"));
            continue;
        };
        let view = crate::descriptor::view(slot);
        out.push_str(&format!("  r{i}+{LIGHTS_AT:#x}: words={raw:08x?} view={view:?}\n"));
        let (base, stride) = match &view {
            Some(crate::descriptor::View::Placed(_, _, d)) => {
                (Some(u64::from(d[10]) | (u64::from(d[11]) << 32)), 0)
            }
            Some(crate::descriptor::View::Unordered(res, _, desc))
            | Some(crate::descriptor::View::Shader(res, desc)) => (
                crate::resource::buffer_bytes(*res as crate::object::This).map(|(p, _)| p as u64),
                desc.map_or(0, |w| w[5]),
            ),
            _ => (None, 0),
        };
        let Some(base) = base else { continue };
        let stride = if stride == 0 { 128 } else { u64::from(stride) };
        out.push_str(&format!("    records at {base:#x}, stride {stride}\n"));
        for r in 0..FULL {
            if let Some(w) = super::preview::read_words(base + r as u64 * stride, (stride / 4).min(32) as usize) {
                out.push_str(&format!("    rec[{r}] = {w:08x?}\n"));
            }
        }
        let planes: Vec<String> = (0..LISTED)
            .filter_map(|r| super::preview::read_words(base + r as u64 * stride + 60, 1))
            .map(|w| format!("{:08x}(n={})", w[0], w[0] >> 24))
            .collect();
        out.push_str(&format!("    dword+60 of rec[0..{LISTED}]: {}\n", planes.join(" ")));
    }
    out
}
