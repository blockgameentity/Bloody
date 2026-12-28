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
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use smallvec::SmallVec;
use victory_vulkan::barrier_ranges::Access;
use victory_vulkan::indirect_clamp::precise::Range;

mod prove;
mod v2;
mod v3;

/// A table slot at or past this index is not looked at.
const SCAN_VIEWS: u64 = 16;

/// What a compute program takes from its root signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Prog {
    /// Every resource it uses can be found from the roots (see the module doc).
    pub ok: bool,
    /// A UAV comes through a root address.
    pub root_uav: bool,
    /// Zero UAVs and zero `Other` resources: provably read-only (no writes at all).
    pub read_only: bool,
    /// Read-only program whose reads may touch the resource heap or table slots >= `SCAN_VIEWS`.
    pub heap_reads: bool,
    /// Asynchronous IR proof slot (`VICTORY_BARRIER_DISJOINT_V2=1`).
    pub proof: Option<prove::ProofRef>,
}

impl Prog {
    pub(crate) const UNRESOLVABLE: Prog = Prog {
        ok: false,
        root_uav: true,
        read_only: false,
        heap_reads: false,
        proof: None,
    };

    /// Whether a dispatch with this program should call [`access`] on the lean fast path.
    #[inline]
    pub(crate) fn can_resolve(self, disjoint_elide: bool, disjoint_v2: bool) -> bool {
        if disjoint_v2 {
            if let Some(proof) = self.proof {
                return match proof.get() {
                    Some(prove::Proven::Unknown) => false,
                    Some(_) => true,
                    None => self.ok,
                };
            }
            return self.ok;
        }
        self.ok || (self.read_only && self.heap_reads && disjoint_elide)
    }
}

const UNRESOLVABLE: Prog = Prog::UNRESOLVABLE;

/// The [`Prog`] of a compute container (its first compute program).
pub(crate) fn summarize(container: &[u8]) -> Prog {
    summarize_with_v2(container, false)
}

fn summarize_with_v2(container: &[u8], enqueue_proof: bool) -> Prog {
    use victory_shader::native::HwStage;
    let Ok(c) = victory_shader::Container::parse(container) else { return UNRESOLVABLE };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else { return UNRESOLVABLE };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else { return UNRESOLVABLE };
    let Some(p) = programs.iter().find(|p| p.stage == HwStage::Cs) else { return UNRESOLVABLE };
    let mut prog = summarize_program(p);
    if enqueue_proof {
        prog.proof = Some(prove::enqueue(p.clone()));
    }
    prog
}

pub(crate) fn summarize_program(p: &victory_shader::native::NativeProgram) -> Prog {
    use victory_shader::native::{ResourceType, RootType};
    let has_other_layout = p.layout.iter().any(|l| {
        !matches!(
            l.root,
            RootType::Constants
                | RootType::Descriptor
                | RootType::Table
                | RootType::ImmediateSampler
                | RootType::SamplerHeap
                | RootType::ResourceHeap
        )
    });
    let has_heap_layout = p.layout.iter().any(|l| l.root == RootType::ResourceHeap);
    let layout_ok = !has_other_layout && !has_heap_layout;
    let mut used_ok = true;
    let mut has_uav = false;
    let mut has_other_res = false;
    let mut has_heap_or_wide_read = false;
    let mut root_uav = false;
    for u in &p.used {
        match u.kind {
            ResourceType::Sampler => {}
            ResourceType::Srv | ResourceType::Cbv => match u.root {
                RootType::Constants | RootType::Descriptor => {}
                RootType::Table if u64::from(u.table_offset_dwords / 8) < SCAN_VIEWS => {}
                RootType::Table | RootType::ResourceHeap => {
                    used_ok = false;
                    has_heap_or_wide_read = true;
                }
                _ => {
                    used_ok = false;
                    has_other_res = true;
                }
            },
            ResourceType::Uav => {
                has_uav = true;
                match u.root {
                    RootType::Constants => {}
                    RootType::Descriptor => root_uav = true,
                    RootType::Table if u64::from(u.table_offset_dwords / 8) < SCAN_VIEWS => {}
                    _ => used_ok = false,
                }
            }
            ResourceType::Other(_) => {
                used_ok = false;
                has_other_res = true;
            }
        }
    }
    let read_only = !has_uav && !has_other_res && !has_other_layout;
    let heap_reads = read_only && (has_heap_layout || has_heap_or_wide_read);
    Prog { ok: layout_ok && used_ok, root_uav, read_only, heap_reads, proof: None }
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
static RESOLVED_READ_ONLY_ALL: AtomicU64 = AtomicU64::new(0);
static BAILS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static NS: AtomicU64 = AtomicU64::new(0);

/// `dispatch_access.*` counters.
pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    if victory_vulkan::barrier_ranges::active_mode() == victory_vulkan::barrier_ranges::Mode::Off
        && !victory_vulkan::barrier_ranges::disjoint_elide_enabled()
    {
        return;
    }
    out.push(("dispatch_access.resolved".to_owned(), RESOLVED.load(Relaxed)));
    out.push(("dispatch_access.resolved_read_only_all".to_owned(), RESOLVED_READ_ONLY_ALL.load(Relaxed)));
    out.push(("dispatch_access.ns".to_owned(), NS.load(Relaxed)));
    for (name, n) in Bail::NAMES.iter().zip(&BAILS) {
        out.push((format!("dispatch_access.bail_{name}"), n.load(Relaxed)));
    }
    v2::fields(out);
    v3::fields(out);
}

/// The access of the dispatch `list` is about to record; `args` is an indirect record's address
/// (`None`: a direct dispatch). `None` when anything cannot be placed.
pub(crate) fn access(list: usize, prog: Prog, args: Option<u64>) -> Option<Access> {
    let lean = crate::list::dispatch_lean::enabled();
    let allow_read_only = victory_vulkan::barrier_ranges::disjoint_elide_enabled();
    let v3_on = victory_vulkan::barrier_ranges::disjoint_v3_enabled();
    let v2_on = victory_vulkan::barrier_ranges::disjoint_v2_enabled();
    let start = (!lean).then(std::time::Instant::now);
    let found = if v3_on {
        let mut params: SmallVec<[(u32, u64); 16]> = SmallVec::new();
        crate::list::roots::parameters_into(list as crate::object::This, true, &mut params);
        v3::resolve(&params, prog, args)
    } else if v2_on {
        if lean {
            let mut params: SmallVec<[(u32, u64); 16]> = SmallVec::new();
            crate::list::roots::parameters_into(list as crate::object::This, true, &mut params);
            v2::resolve(&params, prog, args)
        } else {
            let params = crate::list::roots::parameters_in(list as crate::object::This, true);
            v2::resolve(&params, prog, args)
        }
    } else if lean {
        resolve_lean_with(list, prog, args, allow_read_only)
    } else {
        resolve_with(list, prog, args, allow_read_only)
    };
    if let Some(start) = start {
        NS.fetch_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX), Relaxed);
    }
    match found {
        Ok(access) => {
            RESOLVED.fetch_add(1, Relaxed);
            if access.reads_unknown && access.writes.is_empty() {
                RESOLVED_READ_ONLY_ALL.fetch_add(1, Relaxed);
            }
            Some(access)
        }
        Err(why) => {
            BAILS[why as usize].fetch_add(1, Relaxed);
            None
        }
    }
}

fn normalize_into_arc(v: &mut SmallVec<[Range; 16]>) -> Arc<[Range]> {
    static EMPTY: std::sync::LazyLock<Arc<[Range]>> = std::sync::LazyLock::new(|| Arc::from(&[][..]));
    v.retain(|r| r.1 != 0);
    if v.is_empty() {
        return Arc::clone(&EMPTY);
    }
    if v.len() == 1 {
        let (s, l) = v[0];
        return Arc::from([(s, s.saturating_add(l) - s)]);
    }
    v.sort_unstable();
    let mut write = 0usize;
    for read in 0..v.len() {
        let (s, l) = v[read];
        let e = s.saturating_add(l);
        if write > 0 {
            let last = &mut v[write - 1];
            let last_end = last.0.saturating_add(last.1);
            if s <= last_end {
                last.1 = e.max(last_end) - last.0;
                continue;
            }
        }
        v[write] = (s, e - s);
        write += 1;
    }
    Arc::from(&v[..write])
}

#[cfg(test)]
pub(crate) fn normalize_into_arc_for_test(v: &mut SmallVec<[Range; 16]>) -> Arc<[Range]> {
    normalize_into_arc(v)
}

fn resolve_lean_with(list: usize, prog: Prog, args: Option<u64>, allow_read_only: bool) -> Result<Access, Bail> {
    if allow_read_only && prog.read_only && prog.heap_reads {
        return Ok(Access::read_only_all());
    }
    if !prog.ok {
        return Err(Bail::Program);
    }
    let mut params: SmallVec<[(u32, u64); 16]> = SmallVec::new();
    crate::list::roots::parameters_into(list as crate::object::This, true, &mut params);
    let mut reads: SmallVec<[Range; 16]> = SmallVec::new();
    let mut writes: SmallVec<[Range; 16]> = SmallVec::new();
    if resolve_params(&params, prog, args, allow_read_only, &mut reads, &mut writes)? {
        return Ok(Access::read_only_all());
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

fn resolve_with(list: usize, prog: Prog, args: Option<u64>, allow_read_only: bool) -> Result<Access, Bail> {
    if allow_read_only && prog.read_only && prog.heap_reads {
        // Provably zero UAVs, reads may come from bindless heap or deep table slots:
        // conflicts with any write (RAW/WAR), never with another read-only dispatch (RAR).
        return Ok(Access::read_only_all());
    }
    if !prog.ok {
        return Err(Bail::Program);
    }
    let params = crate::list::roots::parameters_in(list as crate::object::This, true);
    let mut reads: SmallVec<[Range; 16]> = SmallVec::new();
    let mut writes: SmallVec<[Range; 16]> = SmallVec::new();
    if resolve_params(&params, prog, args, allow_read_only, &mut reads, &mut writes)? {
        return Ok(Access::read_only_all());
    }
    Ok(Access::new(reads.into_vec(), writes.into_vec()))
}

fn resolve_params(
    params: &[(u32, u64)],
    prog: Prog,
    args: Option<u64>,
    allow_read_only: bool,
    reads: &mut SmallVec<[Range; 16]>,
    writes: &mut SmallVec<[Range; 16]>,
) -> Result<bool, Bail> {
    use crate::descriptor::View;
    let degrade_ro = |why: Bail| -> Result<bool, Bail> {
        if allow_read_only && prog.read_only {
            Ok(true)
        } else {
            Err(why)
        }
    };
    for &(_, addr) in params {
        if addr < 0x10000 {
            continue;
        }
        // Not readable: nothing the GPU reads either (the pointer guard answers zero).
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let known = crate::list::count_at(addr);
        if known.is_some_and(|n| n > SCAN_VIEWS) {
            return degrade_ro(Bail::WideTable);
        }
        let slots = (end.saturating_sub(addr) / 32).min(known.unwrap_or(SCAN_VIEWS)).min(SCAN_VIEWS);
        let mut any_view = false;
        for i in 0..slots {
            let at = addr + i * 32;
            let Some((view, bufs)) = crate::descriptor::live::view_and_buffers(at) else {
                // A record of a view that is gone: the program may read it.
                if crate::descriptor::record_at(at).is_some() {
                    return degrade_ro(Bail::DeadView);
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
                View::Shader(..) => reads.extend(bufs[0]),
                View::Unordered(res, counter, _) => {
                    for (r, buf) in [res, counter].into_iter().zip(bufs) {
                        match buf {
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
                            return degrade_ro(Bail::PlacedBase);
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
    Ok(false)
}

static PROGS: Mutex<Option<HashMap<String, Prog>>> = Mutex::new(None);

/// The [`Prog`] of the compute program `hash`, summarised once.
pub(crate) fn program(hash: &str, container: &[u8]) -> Prog {
    let v2 = victory_vulkan::barrier_ranges::disjoint_v2_enabled();
    *PROGS
        .lock()
        .get_or_insert_with(Default::default)
        .entry(hash.to_owned())
        .or_insert_with(|| summarize_with_v2(container, v2))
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
        let prog = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };
        let a = access(0xdead_0000, prog, Some(0x8000_0000)).expect("no roots, nothing unresolved");
        assert_eq!(&*a.reads, &[(0x8000_0000, 12)]);
        assert!(a.writes.is_empty());
        assert!(!a.reads_unknown);
    }

    #[test]
    fn read_only_bindless_program_resolves_to_read_only_all_only_when_allowed() {
        use victory_shader::native::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};
        let ro_heap = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: victory_shader::native::StageIo::None,
            code: Vec::new(),
            float_mode: None,
        };
        let prog = summarize_program(&ro_heap);
        assert!(!prog.ok);
        assert!(prog.read_only);
        assert!(prog.heap_reads);
        assert!(resolve_with(0xdead_0000, prog, Some(0x8000_0000), false).is_err());
        let a = resolve_with(0xdead_0000, prog, Some(0x8000_0000), true).expect("read-only heap resolves");
        assert!(a.reads_unknown);
        assert!(a.writes.is_empty());

        // Any UAV in a heap program must stay strictly unresolvable.
        let mut rw_heap = ro_heap;
        rw_heap.used.push(UsedResource {
            kind: ResourceType::Uav,
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        });
        let rw_prog = summarize_program(&rw_heap);
        assert!(!rw_prog.ok);
        assert!(!rw_prog.read_only);
        assert!(!rw_prog.heap_reads);
        assert!(resolve_with(0xdead_0000, rw_prog, None, true).is_err());
    }
}
