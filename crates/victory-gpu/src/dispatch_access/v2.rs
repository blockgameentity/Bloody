//! `VICTORY_BARRIER_DISJOINT_V2=1` dispatch access resolver.
//!
//! Fixes both gaps identified by the live RTX 4090 telemetry and GTA VI shader census:
//! 1. **Texture UAVs AND texture SRVs** are tracked symmetrically by their console memory range
//!    `(base, texture_layout_size(&desc))`, unlocking the 447k `bail_texture_uav` dispatches while
//!    preserving texture RAW/WAR/WAW hazards (including subresource aliases, because the full
//!    texture span is tracked).
//! 2. **IR-proven programs** (`super::prove`) resolve exact `(root_slot, table_slot)` reads and
//!    writes (including wide slots >= 16 up to 255) and safely distinguish heap-read-only shaders
//!    from true `ResourceHeap` writers. `p.used` is never trusted for heap safety.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;
use victory_vulkan::barrier_ranges::Access;
use victory_vulkan::indirect_clamp::precise::Range;

use super::prove::{self, Proven};
use super::{Bail, Prog, SCAN_VIEWS, normalize_into_arc};
use crate::descriptor::View;

static RESOLVED_PROVEN: AtomicU64 = AtomicU64::new(0);
static RESOLVED_TEXTURE_UAV: AtomicU64 = AtomicU64::new(0);
static RESOLVED_READS_UNKNOWN_RW: AtomicU64 = AtomicU64::new(0);
static BAIL_TEXTURE_UNSIZED: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !victory_vulkan::barrier_ranges::disjoint_v2_enabled() {
        return;
    }
    out.push(("dispatch_access.v2.resolved_proven".to_owned(), RESOLVED_PROVEN.load(Relaxed)));
    out.push((
        "dispatch_access.v2.resolved_texture_uav".to_owned(),
        RESOLVED_TEXTURE_UAV.load(Relaxed),
    ));
    out.push((
        "dispatch_access.v2.resolved_reads_unknown_rw".to_owned(),
        RESOLVED_READS_UNKNOWN_RW.load(Relaxed),
    ));
    out.push((
        "dispatch_access.v2.bail_texture_unsized".to_owned(),
        BAIL_TEXTURE_UNSIZED.load(Relaxed),
    ));
    prove::fields(out);
}

#[inline]
pub(super) fn tex_range(addr: u64, desc: &crate::resource::ResourceDesc) -> Option<Range> {
    if addr < 0x10000 {
        return None;
    }
    let size = crate::resource::texture_layout_size(desc)?;
    Some((addr, size.max(1)))
}

/// Resolves one descriptor slot at `at` into byte ranges.
/// Returns `Ok((saw_texture_uav, upgrade_reads_unknown))`.
fn push_view_range(
    at: u64,
    out: &mut SmallVec<[Range; 16]>,
    is_write_slot: bool,
) -> Result<(bool, bool), Bail> {
    let Some((view, bufs, texs)) = crate::descriptor::live::view_and_resources(at) else {
        if crate::descriptor::record_at(at).is_some() {
            return Err(Bail::DeadView);
        }
        return Ok((false, false));
    };
    let mut saw_tex_uav = false;
    match view {
        View::Constant(buf, size) => {
            if buf >= 0x10000 {
                out.push((buf, u64::from(size)));
            }
        }
        View::Shader(res, _) => {
            if let Some(b) = bufs[0] {
                out.push(b);
            } else if res != 0 {
                let Some((addr, desc)) = texs[0] else {
                    if is_write_slot {
                        BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                        return Err(Bail::TextureUav);
                    }
                    return Ok((false, true));
                };
                if let Some(r) = tex_range(addr, &desc) {
                    out.push(r);
                } else {
                    if is_write_slot {
                        BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                        return Err(Bail::TextureUav);
                    }
                    return Ok((false, true));
                }
            }
        }
        View::Unordered(res, counter, _) => {
            for ((r, buf), tex) in [res, counter].into_iter().zip(bufs).zip(texs) {
                if let Some(b) = buf {
                    out.push(b);
                } else if r != 0 {
                    let Some((addr, desc)) = tex else {
                        BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                        return Err(Bail::TextureUav);
                    };
                    let Some(range) = tex_range(addr, &desc) else {
                        BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                        return Err(Bail::TextureUav);
                    };
                    saw_tex_uav = true;
                    out.push(range);
                }
            }
        }
        View::Placed(uav, res, d) => {
            let base = u64::from(d[10]) | u64::from(d[11]) << 32;
            if base < 0x10000 {
                if uav || is_write_slot {
                    return Err(Bail::PlacedBase);
                }
                return Ok((false, true));
            }
            if res[0] == 1 {
                let size = (u64::from(res[4]) | u64::from(res[5]) << 32).max(1);
                out.push((base, size));
            } else {
                let rdesc = crate::resource::ResourceDesc::from_words(res);
                if let Some(range) = tex_range(base, &rdesc) {
                    saw_tex_uav |= uav;
                    out.push(range);
                } else if uav || is_write_slot {
                    BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                    return Err(Bail::TextureUav);
                } else {
                    return Ok((false, true));
                }
            }
        }
        View::Sampler(_) | View::ConsoleSampler(_) => {}
    }
    Ok((saw_tex_uav, false))
}

fn resolve_slot(
    params: &[(u32, u64)],
    root: u32,
    slot: u32,
    out: &mut SmallVec<[Range; 16]>,
    is_write: bool,
) -> Result<(bool, bool), Bail> {
    let Some(&(_, addr)) = params.iter().find(|&&(r, _)| r == root) else {
        return Err(Bail::DeadView);
    };
    if addr < 0x10000 {
        return Ok((false, false));
    }
    let Some(end) = crate::resource::readable_end(addr) else {
        return Ok((false, false));
    };
    let known = crate::list::count_at(addr);
    if known.is_some_and(|n| u64::from(slot) >= n) {
        return Err(Bail::WideTable);
    }
    let Some(at) = u64::from(slot).checked_mul(32).and_then(|o| addr.checked_add(o)) else {
        return Err(Bail::WideTable);
    };
    if at.saturating_add(32) > end {
        return Ok((false, false));
    }
    push_view_range(at, out, is_write)
}

pub(super) fn resolve_proven(
    params: &[(u32, u64)],
    proven: &Proven,
    args: Option<u64>,
) -> Result<Access, Bail> {
    let mut reads: SmallVec<[Range; 16]> = SmallVec::new();
    let mut writes: SmallVec<[Range; 16]> = SmallVec::new();
    let mut reads_unknown = false;
    let mut saw_tex_uav = false;

    match proven {
        Proven::Unknown => return Err(Bail::Program),
        Proven::ReadOnlyHeap => {
            RESOLVED_PROVEN.fetch_add(1, Relaxed);
            return Ok(Access::read_only_all());
        }
        Proven::ReadOnlyExact { reads: r_slots, .. } => {
            for &(root, slot) in r_slots {
                match resolve_slot(params, root, slot, &mut reads, false) {
                    Ok((_, upg)) => reads_unknown |= upg,
                    Err(_) => reads_unknown = true,
                }
                if reads_unknown {
                    break;
                }
            }
        }
        Proven::Exact { reads: r_slots, writes: w_slots, .. } => {
            for &(root, slot) in w_slots {
                let (tex_uav, _) = resolve_slot(params, root, slot, &mut writes, true)?;
                saw_tex_uav |= tex_uav;
            }
            for &(root, slot) in r_slots {
                match resolve_slot(params, root, slot, &mut reads, false) {
                    Ok((_, upg)) => reads_unknown |= upg,
                    Err(_) => reads_unknown = true,
                }
                if reads_unknown {
                    break;
                }
            }
        }
        Proven::ExactWritesHeapReads { writes: w_slots } => {
            reads_unknown = true;
            for &(root, slot) in w_slots {
                let (tex_uav, _) = resolve_slot(params, root, slot, &mut writes, true)?;
                saw_tex_uav |= tex_uav;
            }
        }
    }

    if !reads_unknown && let Some(a) = args {
        reads.push((a, 12));
    }

    RESOLVED_PROVEN.fetch_add(1, Relaxed);
    if saw_tex_uav {
        RESOLVED_TEXTURE_UAV.fetch_add(1, Relaxed);
    }
    if reads_unknown && !writes.is_empty() {
        RESOLVED_READS_UNKNOWN_RW.fetch_add(1, Relaxed);
    }

    if reads_unknown {
        return Ok(Access {
            reads: std::sync::Arc::from([]),
            writes: normalize_into_arc(&mut writes),
            reads_unknown: true,
        });
    }
    if reads.is_empty() && writes.is_empty() {
        return Ok(Access::default());
    }
    Ok(Access {
        reads: normalize_into_arc(&mut reads),
        writes: normalize_into_arc(&mut writes),
        reads_unknown: false,
    })
}

/// V2 table scan for `prog.ok` programs (handles texture UAVs + texture SRVs immediately without
/// waiting for the background proof worker).
pub(super) fn resolve_v1_ok_with_textures(
    params: &[(u32, u64)],
    prog: Prog,
    args: Option<u64>,
) -> Result<Access, Bail> {
    let mut reads: SmallVec<[Range; 16]> = SmallVec::new();
    let mut writes: SmallVec<[Range; 16]> = SmallVec::new();
    let mut reads_unknown = false;
    let mut saw_tex_uav = false;

    for &(_, addr) in params {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let known = crate::list::count_at(addr);
        if known.is_some_and(|n| n > SCAN_VIEWS) {
            return Err(Bail::WideTable);
        }
        let slots = (end.saturating_sub(addr) / 32)
            .min(known.unwrap_or(SCAN_VIEWS))
            .min(SCAN_VIEWS);
        let mut any_view = false;
        for i in 0..slots {
            let at = addr + i * 32;
            let Some((view, bufs, texs)) = crate::descriptor::live::view_and_resources(at) else {
                if crate::descriptor::record_at(at).is_some() {
                    return Err(Bail::DeadView);
                }
                continue;
            };
            any_view = true;
            match view {
                View::Constant(buf, size) => {
                    if buf >= 0x10000 {
                        reads.push((buf, u64::from(size)));
                    }
                }
                View::Shader(res, _) => {
                    if let Some(b) = bufs[0] {
                        reads.push(b);
                    } else if res != 0 {
                        if let Some((taddr, desc)) = texs[0]
                            && let Some(r) = tex_range(taddr, &desc)
                        {
                            reads.push(r);
                        } else {
                            reads_unknown = true;
                        }
                    }
                }
                View::Unordered(res, counter, _) => {
                    for ((r, buf), tex) in [res, counter].into_iter().zip(bufs).zip(texs) {
                        if let Some(b) = buf {
                            writes.push(b);
                        } else if r != 0 {
                            let Some((taddr, desc)) = tex else {
                                BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                                return Err(Bail::TextureUav);
                            };
                            let Some(range) = tex_range(taddr, &desc) else {
                                BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                                return Err(Bail::TextureUav);
                            };
                            saw_tex_uav = true;
                            writes.push(range);
                        }
                    }
                }
                View::Placed(uav, res, d) => {
                    let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                    if base < 0x10000 {
                        if uav {
                            return Err(Bail::PlacedBase);
                        }
                        reads_unknown = true;
                        continue;
                    }
                    if res[0] == 1 {
                        let size = (u64::from(res[4]) | u64::from(res[5]) << 32).max(1);
                        if uav { writes.push((base, size)) } else { reads.push((base, size)) }
                    } else if let Some(range) = tex_range(base, &crate::resource::ResourceDesc::from_words(res)) {
                        if uav {
                            saw_tex_uav = true;
                            writes.push(range);
                        } else {
                            reads.push(range);
                        }
                    } else if uav {
                        BAIL_TEXTURE_UNSIZED.fetch_add(1, Relaxed);
                        return Err(Bail::TextureUav);
                    } else {
                        reads_unknown = true;
                    }
                }
                View::Sampler(_) | View::ConsoleSampler(_) => {}
            }
        }
        if !any_view && let Some((_, _, room)) = crate::resource::device_span(addr) {
            if prog.root_uav { writes.push((addr, room)) } else { reads.push((addr, room)) }
        }
    }

    if !reads_unknown && let Some(a) = args {
        reads.push((a, 12));
    }
    if saw_tex_uav {
        RESOLVED_TEXTURE_UAV.fetch_add(1, Relaxed);
    }
    if reads_unknown && !writes.is_empty() {
        RESOLVED_READS_UNKNOWN_RW.fetch_add(1, Relaxed);
    }
    if reads_unknown {
        return Ok(Access {
            reads: std::sync::Arc::from([]),
            writes: normalize_into_arc(&mut writes),
            reads_unknown: true,
        });
    }
    if reads.is_empty() && writes.is_empty() {
        return Ok(Access::default());
    }
    Ok(Access {
        reads: normalize_into_arc(&mut reads),
        writes: normalize_into_arc(&mut writes),
        reads_unknown: false,
    })
}

/// Top-level V2 entry point for one dispatch.
pub(super) fn resolve(params: &[(u32, u64)], prog: Prog, args: Option<u64>) -> Result<Access, Bail> {
    if let Some(proof_ref) = prog.proof {
        if let Some(proven) = proof_ref.get() {
            return resolve_proven(params, proven, args);
        }
        // Proof still running on background worker: `prog.ok` programs (no heap layout) can
        // safely use the texture-aware table scan immediately; everything else waits.
        if prog.ok {
            return resolve_v1_ok_with_textures(params, prog, args);
        }
        prove::note_pending();
        return Err(Bail::Program);
    }
    if prog.ok {
        return resolve_v1_ok_with_textures(params, prog, args);
    }
    Err(Bail::Program)
}

#[cfg(test)]
#[path = "v2_tests.rs"]
mod tests;
