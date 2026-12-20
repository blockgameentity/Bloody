//! Everything one compute dispatch reads and writes, complete or not at all
//! (`VICTORY_BARRIER_RANGES`, `victory_vulkan::barrier_ranges`).
//!
//! `taint::roots_of` and [`crate::dispatch_hint`] answer "what may this dispatch write": a
//! partial answer is enough there (a write set the scan missed only costs a clamp). A barrier
//! elider needs the opposite: a dispatch is judged by ranges only when *every* byte it can touch
//! is named, so this resolver gives up (`None`, and the stream keeps the barriers around the
//! dispatch) at the first thing it cannot place. It reads the same state the clamp hint reads,
//! at the same moment: the root arguments of the list, the descriptor records of the tables.
//!
//! A dispatch resolves when
//!
//! * its compute program is parsed and every SRV/CBV/UAV it uses comes through a root constant, a root
//!   descriptor (a 64-bit address) or a descriptor table at one of the first 16 views (no resource
//!   heap, no `Other` resource, no dynamic indexing past the scan: [`Prog::ok`]);
//! * every root argument that holds views names live ones: a view record whose resource is gone,
//!   a texture UAV (written into an image keyed by address, which a buffer range cannot name) or a
//!   table longer than the 16 views scanned makes it unresolved;
//! * an indirect dispatch's argument record is known (it is read: `(args, 12)`).
//!
//! Ranges are the title's addresses of *whole* buffers (a root address: the rest of its import):
//! two views of one buffer conflict. A root descriptor is a write when the program has any root
//! UAV (the recorder's per-slot kinds are one global word, not per list), a read otherwise. Texture
//! SRVs are not tracked (their images are made from memory at stamp time, never written through a
//! buffer). What is *not* seen: a pointer the program loads from memory and dereferences, and
//! two title addresses of the same pages (`xmem` aliases): the limits `precise` has too.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::barrier_ranges::Access;
use victory_vulkan::indirect_clamp::precise::Range;

/// A table slot at or past this index is not looked at.
const SCAN_VIEWS: u64 = 16;

/// What a compute program takes from its root signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Prog {
    /// Every resource it uses can be found from the roots (see the module doc).
    pub ok: bool,
    /// A UAV comes through a root address.
    pub root_uav: bool,
}

const UNRESOLVABLE: Prog = Prog { ok: false, root_uav: true };

/// The [`Prog`] of a compute container (its first compute program).
pub(crate) fn summarize(container: &[u8]) -> Prog {
    use victory_shader::native::{HwStage, ResourceType, RootType};
    let Ok(c) = victory_shader::Container::parse(container) else { return UNRESOLVABLE };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else { return UNRESOLVABLE };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else { return UNRESOLVABLE };
    let Some(p) = programs.iter().find(|p| p.stage == HwStage::Cs) else { return UNRESOLVABLE };
    let layout_ok = p.layout.iter().all(|l| {
        matches!(
            l.root,
            RootType::Constants | RootType::Descriptor | RootType::Table | RootType::ImmediateSampler | RootType::SamplerHeap
        )
    });
    let used_ok = p.used.iter().all(|u| match u.kind {
        ResourceType::Sampler => true,
        ResourceType::Srv | ResourceType::Cbv | ResourceType::Uav => match u.root {
            RootType::Constants | RootType::Descriptor => true,
            RootType::Table => u64::from(u.table_offset_dwords / 8) < SCAN_VIEWS,
            _ => false,
        },
        ResourceType::Other(_) => false,
    });
    let root_uav = p.used.iter().any(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor);
    Prog { ok: layout_ok && used_ok, root_uav }
}

/// Why a dispatch's access is not known.
#[derive(Clone, Copy, Debug)]
enum Bail {
    Program,
    WideTable,
    DeadView,
    TextureUav,
    PlacedBase,
}

impl Bail {
    const NAMES: [&'static str; 5] = ["program", "wide_table", "dead_view", "texture_uav", "placed_base"];
}

static RESOLVED: AtomicU64 = AtomicU64::new(0);
static BAILS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static NS: AtomicU64 = AtomicU64::new(0);

/// `dispatch_access.*` counters.
pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    if victory_vulkan::barrier_ranges::mode() == victory_vulkan::barrier_ranges::Mode::Off {
        return;
    }
    out.push(("dispatch_access.resolved".to_owned(), RESOLVED.load(Relaxed)));
    out.push(("dispatch_access.ns".to_owned(), NS.load(Relaxed)));
    for (name, n) in Bail::NAMES.iter().zip(&BAILS) {
        out.push((format!("dispatch_access.bail_{name}"), n.load(Relaxed)));
    }
}

fn buffer_of(r: usize) -> Option<Range> {
    (r != 0).then(|| crate::resource::buffer_bytes(r as _)).flatten().map(|(d, s)| (d as u64, s))
}

/// The access of the dispatch `list` is about to record; `args` is an indirect record's address
/// (`None`: a direct dispatch). `None` when anything cannot be placed.
pub(crate) fn access(list: usize, prog: Prog, args: Option<u64>) -> Option<Access> {
    let start = std::time::Instant::now();
    let found = resolve(list, prog, args);
    NS.fetch_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX), Relaxed);
    match found {
        Ok(access) => {
            RESOLVED.fetch_add(1, Relaxed);
            Some(access)
        }
        Err(why) => {
            BAILS[why as usize].fetch_add(1, Relaxed);
            None
        }
    }
}

fn resolve(list: usize, prog: Prog, args: Option<u64>) -> Result<Access, Bail> {
    use crate::descriptor::View;
    if !prog.ok {
        return Err(Bail::Program);
    }
    let (mut reads, mut writes): (Vec<Range>, Vec<Range>) = (Vec::new(), Vec::new());
    for (_, addr) in crate::list::roots::parameters_in(list as crate::object::This, true) {
        if addr < 0x10000 {
            continue;
        }
        // Not readable: nothing the GPU reads either (the pointer guard answers zero).
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let known = crate::list::count_at(addr);
        if known.is_some_and(|n| n > SCAN_VIEWS) {
            return Err(Bail::WideTable);
        }
        let slots = (end.saturating_sub(addr) / 32).min(known.unwrap_or(SCAN_VIEWS)).min(SCAN_VIEWS);
        let mut any_view = false;
        for i in 0..slots {
            let at = addr + i * 32;
            let Some(view) = crate::descriptor::view(at) else {
                // A record of a view that is gone: the program may read it.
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
                View::Shader(res, _) => reads.extend(buffer_of(res)),
                View::Unordered(res, counter, _) => {
                    for r in [res, counter] {
                        match buffer_of(r) {
                            Some(b) => writes.push(b),
                            None if r != 0 => return Err(Bail::TextureUav),
                            None => {}
                        }
                    }
                }
                View::Placed(uav, res, d) => {
                    if res[0] == 1 {
                        let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                        if base < 0x10000 {
                            return Err(Bail::PlacedBase);
                        }
                        let size = (u64::from(res[4]) | u64::from(res[5]) << 32).max(1);
                        if uav { writes.push((base, size)) } else { reads.push((base, size)) }
                    } else if uav {
                        return Err(Bail::TextureUav);
                    }
                }
                View::Sampler(_) | View::ConsoleSampler(_) => {}
            }
        }
        if !any_view && let Some((_, _, room)) = crate::resource::device_span(addr) {
            if prog.root_uav { writes.push((addr, room)) } else { reads.push((addr, room)) }
        }
    }
    if let Some(a) = args {
        reads.push((a, 12));
    }
    Ok(Access::new(reads, writes))
}

static PROGS: Mutex<Option<HashMap<String, Prog>>> = Mutex::new(None);

/// The [`Prog`] of the compute program `hash`, summarised once.
pub(crate) fn program(hash: &str, container: &[u8]) -> Prog {
    *PROGS.lock().get_or_insert_with(Default::default).entry(hash.to_owned()).or_insert_with(|| summarize(container))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unparsable_container_resolves_nothing() {
        assert_eq!(summarize(&[1, 2, 3]), UNRESOLVABLE);
    }

    #[test]
    fn a_program_that_did_not_summarise_never_resolves() {
        assert!(access(0x1234, UNRESOLVABLE, None).is_none());
        assert!(BAILS[Bail::Program as usize].load(Relaxed) >= 1);
    }

    #[test]
    fn a_list_with_no_roots_resolves_to_its_args_only() {
        let prog = Prog { ok: true, root_uav: false };
        let a = access(0xdead_0000, prog, Some(0x8000_0000)).expect("no roots, nothing unresolved");
        assert_eq!(&*a.reads, &[(0x8000_0000, 12)]);
        assert!(a.writes.is_empty());
    }
}
