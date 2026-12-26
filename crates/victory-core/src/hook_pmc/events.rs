//! The events of the group, and what turns two readings into figures.
//!
//! P core (Golden Cove) only: the raw codes mean something else on another core. Kernel events 0x01..=0x8f and 0xd1 fit
//! general counters 0-3 only, so the first four raw events fill those; the last three sit on 4-7. `cycles` takes the
//! eighth, as the NMI watchdog holds the fixed cycle counter. Nothing more fits without multiplexing.

/// Events of the whole group.
pub const EVENTS: usize = 10;
/// Fields of a reading: wall ns, on-CPU ns, then the events.
pub const FIELDS: usize = 2 + EVENTS;
pub const WALL: usize = 0;
pub const ON_CPU: usize = 1;
/// Where `ref_cycles` is in a reading: it ticks at the TSC rate while the thread runs in user mode.
pub const REF: usize = 3;

pub const NAMES: [&str; FIELDS] = [
    "wall_ns", "on_cpu_ns", "cycles", "ref_cycles", "instructions", "l2_miss", "l3_miss", "walks", "walk_cycles",
    "core_cycles", "load_stall_cycles", "fetch_starved_cycles",
];

/// How the kernel is asked for an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    /// `PERF_TYPE_HARDWARE` id.
    Generic(u64),
    /// Raw event, umask, cmask.
    Raw(u64, u64, u64),
}

/// The leader first; the least needed last (a machine with fewer free counters drops from the end).
pub const CODES: [Code; EVENTS] = [
    Code::Generic(0),
    Code::Generic(9),
    Code::Generic(1),
    // MEM_LOAD_RETIRED.L2_MISS, .L3_MISS: retired demand loads (no stores, no prefetches).
    Code::Raw(0xd1, 0x10, 0),
    Code::Raw(0xd1, 0x20, 0),
    // DTLB_LOAD_MISSES.WALK_COMPLETED, .WALK_ACTIVE.
    Code::Raw(0x12, 0x0e, 0),
    Code::Raw(0x12, 0x10, 1),
    // CPU_CLK_UNHALTED.DISTRIBUTED: a cycle counts half while the SMT sibling runs too.
    Code::Raw(0xec, 0x02, 0),
    // EXE_ACTIVITY.BOUND_ON_LOADS: nothing executes and a load is outstanding.
    Code::Raw(0xa6, 0x21, 5),
    // IDQ_BUBBLES.CYCLES_0_UOPS_DELIV.CORE: the front end delivers nothing though the back end could take it.
    Code::Raw(0x9c, 0x01, 6),
];

/// `(attr.type, attr.config)` for the PMU of type `pmu`.
pub fn attr_of(code: Code, pmu: u32) -> (u32, u64) {
    match code {
        Code::Generic(id) => (0, u64::from(pmu) << 32 | id),
        Code::Raw(event, umask, cmask) => (pmu, event | umask << 8 | cmask << 24),
    }
}

/// `VICTORY_HOOK_PMC`: 0 = off, else one span in this many. `1` and `on` are the default of 64; `=2` and up is the N.
pub fn parse_every(v: Option<&str>) -> u32 {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some("1" | "on") => 64,
        Some(n) => n.parse().map_or(0, |n: u32| n.min(1 << 20)),
    }
}

/// A sysfs CPU list (`0-15,20`) holds `cpu`.
pub fn list_holds(list: &str, cpu: u32) -> bool {
    list.trim().split(',').any(|part| {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        matches!((a.trim().parse::<u32>(), b.trim().parse::<u32>()), (Ok(a), Ok(b)) if (a..=b).contains(&cpu))
    })
}

/// One reading of the calling thread's group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub v: [u64; FIELDS],
    /// Time the group was enabled and not counting, so far: it grows on an E core and under multiplexing.
    pub idle_ns: u64,
}

/// What passed between two readings. Signed: the cost of a reading taken off a tiny span may leave less than nothing,
/// and cutting that at 0 would add up.
pub type Delta = [i64; FIELDS];

/// `None` when the group did not count all of the time between them.
pub fn between(a: &Reading, b: &Reading) -> Option<Delta> {
    (a.idle_ns == b.idle_ns).then(|| std::array::from_fn(|i| b.v[i].wrapping_sub(a.v[i]) as i64))
}

pub fn add(to: &mut Delta, d: &Delta) {
    to.iter_mut().zip(d).for_each(|(t, d)| *t += d);
}

pub fn sub(from: &mut Delta, d: &Delta) {
    from.iter_mut().zip(d).for_each(|(t, d)| *t -= d);
}

/// The median of each field.
pub fn median(samples: &[Delta]) -> Delta {
    std::array::from_fn(|i| {
        let mut col: Vec<i64> = samples.iter().map(|s| s[i]).collect();
        col.sort_unstable();
        col.get(col.len() / 2).copied().unwrap_or(0)
    })
}

/// A counter of `width` bits read by `rdpmc`, on top of the kernel's `offset`.
pub fn counter_value(offset: i64, raw: u64, width: u32) -> u64 {
    let shift = 64 - width.clamp(1, 64);
    offset.wrapping_add((raw << shift) as i64 >> shift) as u64
}

/// TSC ticks in ns with the kernel's `time_mult` and `time_shift`.
#[inline]
pub fn tsc_ns(tsc: u64, mult: u32, shift: u16) -> u64 {
    ((u128::from(tsc) * u128::from(mult)) >> shift) as u64
}
