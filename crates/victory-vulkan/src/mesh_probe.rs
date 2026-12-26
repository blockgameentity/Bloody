//! Host half of `VICTORY_MESH_PROBE` (`victory-spirv-emit`'s `mesh_probe`):
//! the counter buffer the translated mesh programs add to, its address in
//! parameter slot [`SLOT`] of every slice, and a once-a-second log of the
//! counts by program.

use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

pub mod empty;

/// Must equal `victory_spirv_emit::emitter::mesh_probe::SLOT` (checked by a
/// `victory-gpu` test, the crate that sees both).
pub const SLOT: u32 = 61;
/// The word of a bucket `VICTORY_LOOP_LIMIT_COUNT=1` adds to when a lane leaves a loop at its bound
/// (`victory_spirv_emit` `loop_count`; after the seed comparison, words 112-191).
pub const LOOP_LIMIT_WORD: usize = 192;
pub const BUCKETS: u32 = 4096;
pub const WORDS: u32 = 196;
const N: usize = WORDS as usize;
type Words = [u64; N];
const BYTES: u64 = BUCKETS as u64 * WORDS as u64 * 4;

/// Whether the probe is on (`VICTORY_MESH_PROBE=wcull`, `wcull:far`, `naninit`, `count` or `empty`).
pub fn enabled() -> bool {
    mesh_modes() || empty::enabled() || loop_limit_count()
}

/// `VICTORY_LOOP_LIMIT_COUNT=1`: translated loops add to [`LOOP_LIMIT_WORD`] of their program's bucket when a
/// lane leaves at `VICTORY_LOOP_LIMIT`; the reader logs `loop limit hit: <program> N` (translation-keyed).
pub fn loop_limit_count() -> bool {
    // Asked twice by every compute `SetPipelineState` on the title's job threads: read once.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOOP_LIMIT_COUNT").is_some_and(|v| v == "1"))
}

/// One of the `VICTORY_MESH_PROBE` modes this file logs ([`empty`] writes its own table).
fn mesh_modes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MESH_PROBE").is_ok_and(|v| v == "wcull" || v == "wcull:far" || v == "naninit" || v == "count"))
}

static ADDRESS: AtomicU64 = AtomicU64::new(0);
static HOST: AtomicU64 = AtomicU64::new(0);

/// The counter buffer's device address, once [`open`] made it.
pub fn address() -> Option<u64> {
    Some(ADDRESS.load(Relaxed)).filter(|a| *a != 0)
}

fn names() -> &'static Mutex<HashMap<u32, BTreeSet<String>>> {
    static N: OnceLock<Mutex<HashMap<u32, BTreeSet<String>>>> = OnceLock::new();
    N.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The bucket of a program hash: its first 16 hex digits modulo [`BUCKETS`].
pub fn bucket(hash: &str) -> u32 {
    let digits = &hash[..hash.len().min(16)];
    (u64::from_str_radix(digits, 16).unwrap_or(0) % u64::from(BUCKETS)) as u32
}

/// A mesh program `hash` named `label` was bound: what its bucket is called in the log.
pub fn note(hash: &str, label: &str) {
    if !enabled() {
        return;
    }
    let b = bucket(hash);
    let mut n = names().lock();
    let set = n.entry(b).or_default();
    if set.len() < 4 {
        set.insert(label.to_owned());
    }
}

/// Makes the counter buffer and starts the reader. Idempotent; nothing when off.
pub fn open(device: &crate::device::Device) -> Result<(), String> {
    if !enabled() || address().is_some() {
        return Ok(());
    }
    if !device.extensions.buffer_device_address {
        return Err("no bufferDeviceAddress: the mesh probe counts nothing".to_owned());
    }
    // SAFETY: the device is live and outlives the heap, which is never freed.
    let heap = unsafe { device.heap(crate::resource::Class::Upload, BYTES)? };
    let address = heap.address().ok_or("the mesh probe's heap has no device address")?;
    let at = heap.pointer().ok_or("the mesh probe's heap is not host-visible")?;
    std::mem::forget(heap);
    // SAFETY: `BYTES` mapped bytes, never freed (forgotten above).
    unsafe { std::ptr::write_bytes(at.as_ptr(), 0, BYTES as usize) };
    HOST.store(at.as_ptr() as u64, Relaxed);
    ADDRESS.store(address, Relaxed);
    tracing::warn!(address = format_args!("{address:#x}"), "VICTORY_MESH_PROBE: counting mesh positions (slot 61)");
    std::thread::Builder::new()
        .name("mesh-probe".into())
        .spawn(reader)
        .map_err(|e| format!("mesh probe reader: {e}"))?;
    Ok(())
}

/// The counters as the GPU left them: `(bucket, words)` with any count (see
/// [`WORDS`]; `wcull*`: vertices, bad w, far; `naninit`: vertex slots,
/// positions exported, primitive slots, primitives exported).
/// Held while the counters are read; [`close`] takes it to retire the mapping.
static READING: Mutex<()> = Mutex::new(());

/// No more reads of the counter buffer (a replay calls it before its device goes away: the
/// reader thread read the unmapped buffer at exit, SIGSEGV in `rp-seed2`).
pub fn close() {
    if empty::enabled() {
        empty::publish(true);
    }
    let _gate = READING.lock();
    HOST.store(0, Relaxed);
}

fn read() -> Vec<(u32, Words)> {
    let _gate = READING.lock();
    let host = HOST.load(Relaxed);
    if host == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for bucket in 0..BUCKETS {
        let mut w: Words = [0u64; N];
        for (k, v) in w.iter_mut().enumerate() {
            let at = host + (u64::from(bucket * WORDS) + k as u64) * 4;
            // SAFETY: inside the mapped, never-freed counter buffer; a torn read of a counter
            // the GPU is adding to is one count off, which a once-a-second log can take.
            *v = u64::from(unsafe { std::ptr::read_volatile(at as *const u32) });
        }
        if w.iter().any(|&x| x != 0) {
            out.push((bucket, w));
        }
    }
    out
}

/// `naninit`: the slots no export wrote, `(vertices, primitives)` (allocated
/// minus exported; an export counted twice cannot make it negative).
pub fn unexported(w: &[u64]) -> (u64, u64) {
    (w[0].saturating_sub(w[1]), w[2].saturating_sub(w[3]))
}

/// `naninit`: per host subgroup k (`LocalInvocationIndex >> 5`; console wave
/// `k >> 1`) the vertex and primitive slots no export wrote, of those
/// allocated, and the histogram of allocated vertex counts.
pub fn subgroups(w: &[u64]) -> String {
    let per: Vec<String> = (0..4)
        .map(|k| {
            let (va, ve, pa, pe) = (w[4 + k], w[8 + k], w[16 + k], w[20 + k]);
            format!("sg{k} v {}/{va} p {}/{pa} reached v {} p {}", va.saturating_sub(ve), pa.saturating_sub(pe), w[24 + k], w[28 + k])
        })
        .collect();
    format!("unexported/allocated {}; verts 0-32 {} 33-64 {} 65-96 {} 97+ {}", per.join(", "), w[12], w[13], w[14], w[15])
}

/// `naninit`: per watched readfirstlane site i, by host subgroup: invocations
/// whose result differs from lane 0's, and whose operand varied within its
/// subgroup; then the pointer guard's refusals by subgroup (outside the ranges,
/// below the minimum address).
pub fn sites(w: &[u64]) -> String {
    let row = |base: usize| (0..4).map(|k| w[base + k].to_string()).collect::<Vec<_>>().join("/");
    let per: Vec<String> = (0..4).map(|i| format!("rfl{i} differs {} varied {}", row(32 + 4 * i), row(48 + 4 * i))).collect();
    format!("{}; guard refused {} below-min {}", per.join(", "), row(64), row(68))
}


/// `naninit`: the refused addresses a program recorded (words 72 and 80..112 of its bucket),
/// each with the invocation that asked and the nearest import below and above it
/// (`imports`: `(device address, length)`, as `sanitize::imports`).
pub fn refused(w: &[u64], imports: &[(u64, u64)]) -> String {
    let n = w[72].min(16) as usize;
    let rows: Vec<String> = (0..n)
        .filter(|i| w[81 + 2 * i] & 0x8000_0000 != 0)
        .map(|i| {
            let (lo, hi) = (w[80 + 2 * i], w[81 + 2 * i]);
            let addr = ((hi & 0xffff) << 32) | lo;
            let lid = (hi >> 16) & 0x7fff;
            let inside = imports.iter().find(|(s, l)| addr >= *s && addr < s + l);
            let below = imports.iter().filter(|(s, l)| s + l <= addr).max_by_key(|(s, l)| s + l);
            let above = imports.iter().filter(|(s, _)| *s > addr).min_by_key(|(s, _)| *s);
            let near = match inside {
                Some((s, l)) => format!("inside import {s:#x}..{:#x} (not in the guard table)", s + l),
                None => format!(
                    "below {} above {}",
                    below.map_or("none".into(), |(s, l)| format!("{s:#x}..{:#x} (+{:#x})", s + l, addr - (s + l))),
                    above.map_or("none".into(), |(s, l)| format!("{s:#x}..{:#x} (-{:#x})", s + l, s - addr))
                ),
            };
            format!("{addr:#x} lid {lid} sg{} {near}", (lid >> 5).min(3))
        })
        .collect();
    format!("{} refused, first {}: {}", w[72], rows.len(), rows.join("; "))
}
/// One line per program that compared seeds (`count` / `naninit`): its seeds, sites and subgroup
/// counts as the GPU left them. For a replay, which ends before the reader's next second.
pub fn seed_lines() -> Vec<String> {
    let n = names().lock();
    read()
        .into_iter()
        .filter(|(_, w)| w[152..156].iter().any(|&x| x > 0))
        .map(|(b, w)| {
            let label = n.get(&b).map(|s| s.iter().cloned().collect::<Vec<_>>().join("|")).unwrap_or_else(|| format!("bucket {b}"));
            format!("{label}: {}; {}; {}", seeds(&w), sites(&w), subgroups(&w))
        })
        .collect()
}

/// One line per program whose pointer guard refused anything (mesh or compute, `count` / `naninit`):
/// refusals by host subgroup and the recorded addresses. For a replay.
pub fn refusal_lines() -> Vec<String> {
    let n = names().lock();
    let imports = crate::sanitize::imports();
    read()
        .into_iter()
        .filter(|(_, w)| w[64..72].iter().any(|&x| x > 0))
        .map(|(b, w)| {
            let label = n.get(&b).map(|s| s.iter().cloned().collect::<Vec<_>>().join("|")).unwrap_or_else(|| format!("bucket {b}"));
            let row = |base: usize| (0..4).map(|k| w[base + k].to_string()).collect::<Vec<_>>().join("/");
            format!("{label}: guard refused {} below-min {}; {}", row(64), row(68), refused(&w, &imports))
        })
        .collect()
}

/// `naninit` or `count`: the counters of `naninit` (`count` without its writes).
fn naninit() -> bool {
    std::env::var("VICTORY_MESH_PROBE").is_ok_and(|v| v == "naninit" || v == "count")
}

/// Root-seed names, by index (`victory_spirv_emit` `mesh_probe_seeds`).
const SEED_NAMES: [&str; 10] =
    ["slot1.lo", "slot1.hi", "slot2.lo", "slot2.hi", "slot3.lo", "slot3.hi", "slot4.lo", "slot4.hi", "table1.view0.lo", "table1.view0.hi"];

/// The seed comparison of one program (words 112..192): subgroups that compared, by subgroup;
/// every seed that differed from lane 0's somewhere, by subgroup; the first recorded differences.
pub fn seeds(w: &[u64]) -> String {
    let row = |base: usize| (0..4).map(|k| w[base + k].to_string()).collect::<Vec<_>>().join("/");
    let differs: Vec<String> = (0..10)
        .filter(|i| (0..4).any(|k| w[112 + 4 * i + k] > 0))
        .map(|i| format!("{} {}", SEED_NAMES[i], row(112 + 4 * i)))
        .collect();
    let n = w[156].min(8) as usize;
    let recs: Vec<String> = (0..n)
        .filter(|r| w[160 + 4 * r] & 0x8000_0000 != 0)
        .map(|r| {
            let at = 160 + 4 * r;
            let lid = w[at] & 0x7fff_ffff;
            let name = SEED_NAMES.get(w[at + 1] as usize).copied().unwrap_or("?");
            format!("lid {lid} sg{} {name} {:#x} vs lane0 {:#x}", (lid >> 5).min(3), w[at + 2], w[at + 3])
        })
        .collect();
    format!(
        "seeds compared by sg {}; differing {}; {} records: {}",
        row(152),
        if differs.is_empty() { "none".to_owned() } else { differs.join(", ") },
        w[156],
        recs.join("; ")
    )
}

/// `loop limit hit: <program> <cumulative lanes>` for each program whose count grew since `last`.
fn loop_limit_lines(now: &[(u32, Words)], last: &HashMap<u32, Words>) -> Vec<String> {
    let n = names().lock();
    now.iter()
        .filter(|(b, w)| w[LOOP_LIMIT_WORD] > last.get(b).map_or(0, |l| l[LOOP_LIMIT_WORD]))
        .map(|(b, w)| {
            let label = n.get(b).map(|s| s.iter().cloned().collect::<Vec<_>>().join("|")).unwrap_or_else(|| format!("bucket {b}"));
            format!("loop limit hit: {label} {} (by loop rank 0/1/2+: {}/{}/{}; ranks by console offset, see the translation line 'loop limit counter')", w[LOOP_LIMIT_WORD], w[LOOP_LIMIT_WORD + 1], w[LOOP_LIMIT_WORD + 2], w[LOOP_LIMIT_WORD + 3])
        })
        .collect()
}

fn reader() {
    let mut last: HashMap<u32, Words> = HashMap::new();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        if empty::enabled() {
            empty::publish(false);
            if !loop_limit_count() {
                continue;
            }
        }
        let now = read();
        let changed = now.iter().any(|(b, w)| last.get(b) != Some(w));
        if !changed {
            continue;
        }
        for line in loop_limit_lines(&now, &last) {
            tracing::warn!("{line}");
        }
        if !mesh_modes() {
            last = now.into_iter().collect();
            continue;
        }
        let mut sum: Words = [0u64; N];
        for (_, w) in &now {
            for k in 0..N {
                sum[k] += w[k];
            }
        }
        let n = names().lock();
        let label = |b: &u32| n.get(b).map(|s| s.iter().cloned().collect::<Vec<_>>().join("|")).unwrap_or_else(|| format!("bucket {b}"));
        if naninit() {
            let mut rows: Vec<&(u32, Words)> = now.iter().filter(|(_, w)| unexported(w) != (0, 0) || w[1] > w[0] || w[3] > w[2]).collect();
            rows.sort_by_key(|(_, w)| std::cmp::Reverse(unexported(w).0 * 4 + unexported(w).1));
            let lines: Vec<String> = rows
                .iter()
                .take(20)
                .map(|(b, w)| {
                    let (v, p) = unexported(w);
                    format!("{}: {v} of {} vertex slots and {p} of {} primitive slots unexported (exported {} / {}); {}; {}; {}", label(b), w[0], w[2], w[1], w[3], subgroups(w), sites(w), seeds(w))
                })
                .collect();
            for (b, w) in &now {
                if w[72] > 0 && last.get(b).map_or(0, |l| l[72].min(16)) < w[72].min(16) {
                    tracing::warn!(program = %label(b), refused = %refused(w, &crate::sanitize::imports()), "mesh probe: pointer-guard refusals");
                }
                if w[156] > 0 && last.get(b).map_or(0, |l| l[156].min(8)) < w[156].min(8) {
                    tracing::warn!(program = %label(b), seeds = %seeds(w), "mesh probe: root seeds differ between host subgroups of one workgroup");
                }
            }
            drop(n);
            let (v, p) = unexported(&sum);
            tracing::warn!(meshlets = sum[12] + sum[13] + sum[14] + sum[15], vertex_slots = sum[0], positions = sum[1], unexported_vertices = v, primitive_slots = sum[2], primitives = sum[3], unexported_primitives = p, by_subgroup = %subgroups(&sum), readfirstlane = %sites(&sum), programs = now.len(), top = ?lines, "mesh probe naninit: slots no export wrote, by mesh program (cumulative)");
        } else {
            let mut rows: Vec<&(u32, Words)> = now.iter().filter(|(_, w)| w[1] + w[2] > 0).collect();
            rows.sort_by_key(|(_, w)| std::cmp::Reverse(w[1] * 4 + w[2]));
            let lines: Vec<String> = rows
                .iter()
                .take(15)
                .map(|(b, w)| {
                    let delta = last.get(b).map_or(w[1], |l| w[1].saturating_sub(l[1]));
                    format!("{}: bad w {} (+{delta}/s), far {} of {} vertices", label(b), w[1], w[2], w[0])
                })
                .collect();
            drop(n);
            tracing::warn!(vertices = sum[0], bad_w = sum[1], far = sum[2], programs = now.len(), top = ?lines, "mesh probe: positions by mesh program (cumulative)");
        }
        last = now.into_iter().collect();
    }

}

#[cfg(test)]
mod tests {
    #[test]
    fn seed_differences_name_the_seed_and_the_lane() {
        let mut w = [0u64; super::N];
        w[152..156].copy_from_slice(&[5, 5, 5, 5]);
        w[112 + 4 * 8 + 1] = 32;
        w[156] = 1;
        w[160..164].copy_from_slice(&[0x8000_0000 | 40, 8, 0x3faa_799c, 0x0042_0000]);
        let s = super::seeds(&w);
        assert_eq!(s, "seeds compared by sg 5/5/5/5; differing table1.view0.lo 0/32/0/0; 1 records: lid 40 sg1 table1.view0.lo 0x3faa799c vs lane0 0x420000");
    }

    #[test]
    fn refused_addresses_name_the_lane_and_the_nearest_imports() {
        let mut w = [0u64; super::N];
        w[72] = 3;
        let addr: u64 = 0x2_1234_5678;
        w[80] = addr & 0xffff_ffff;
        w[81] = (addr >> 32) | (40 << 16) | 0x8000_0000;
        w[82] = 0x2000;
        w[83] = 0x8000_0000;
        let imports = [(0x2_1200_0000, 0x10_0000), (0x2_2000_0000, 0x1000), (0x1000, 0x2000)];
        let s = super::refused(&w, &imports);
        assert!(s.starts_with("3 refused, first 2: 0x212345678 lid 40 sg1 below 0x212000000..0x212100000 (+0x245678) above 0x220000000..0x220001000 (-0xdcba988)"), "{s}");
        assert!(s.contains("0x2000 lid 0 sg0 inside import 0x1000..0x3000"), "{s}");
    }

    #[test]
    fn buckets_take_the_first_16_digits() {
        assert_eq!(super::bucket("0000000000001001"), 1);
        assert_eq!(super::bucket("be45bb1201a39982ffff"), super::bucket("be45bb1201a39982"));
    }

    #[test]
    fn unexported_is_allocated_minus_exported_and_never_negative() {
        assert_eq!(super::unexported(&[128, 100, 64, 64]), (28, 0));
        assert_eq!(super::unexported(&[10, 12, 4, 1]), (0, 3));
        let mut w = [0u64; super::N];
        (w[4], w[5], w[8], w[9]) = (32, 32, 32, 0);
        (w[16], w[20], w[13]) = (10, 4, 7);
        w[33] = 5;
        w[69] = 2;
        assert_eq!(super::sites(&w), "rfl0 differs 0/5/0/0 varied 0/0/0/0, rfl1 differs 0/0/0/0 varied 0/0/0/0, rfl2 differs 0/0/0/0 varied 0/0/0/0, rfl3 differs 0/0/0/0 varied 0/0/0/0; guard refused 0/0/0/0 below-min 0/2/0/0");
        assert_eq!(super::subgroups(&w), "unexported/allocated sg0 v 0/32 p 6/10 reached v 0 p 0, sg1 v 32/32 p 0/0 reached v 0 p 0, sg2 v 0/0 p 0/0 reached v 0 p 0, sg3 v 0/0 p 0/0 reached v 0 p 0; verts 0-32 0 33-64 7 65-96 0 97+ 0");
    }
}
