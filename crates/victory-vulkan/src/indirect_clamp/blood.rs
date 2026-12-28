//! Blood AVX2 acceleration switch and scratch helpers for `indirect_clamp`.
//!
//! Default ON when the CPU supports AVX2 + BMI1; set `VICTORY_BLOOD_INDIRECT_PLAN=0`
//! to force the original pure-Rust paths.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_blood::indirect_plan as bp;

use super::precise::{Range, Record};
use crate::stream::Command;

/// Maximum SPIR-V ID bound backed by thread-local scratch in `writes::scan`.
const MAX_SCRATCH_BOUND: usize = 1 << 20;

/// Whether the Blood `indirect_plan` kernels are enabled (`VICTORY_BLOOD_INDIRECT_PLAN=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_BLOOD_INDIRECT_PLAN")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
        && bp::supported();
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

thread_local! {
    static WRITES_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static HOIST_TAGS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static PAIRS_SCRATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with `ranges` flattened into a reusable `(start, len)` `u64` scratch buffer.
#[inline]
pub(crate) fn with_pairs<R>(ranges: &[Range], f: impl FnOnce(&[u64]) -> R) -> R {
    PAIRS_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.reserve(ranges.len() * 2);
        for &(s, l) in ranges {
            buf.push(s);
            buf.push(l);
        }
        f(&buf)
    })
}

/// Runs `f` with `records` flattened into a reusable `(start, len, in_uav)` stride-3 buffer.
#[inline]
pub(crate) fn with_records<R>(records: &[Record], f: impl FnOnce(&[u64]) -> R) -> R {
    PAIRS_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.reserve(records.len() * 3);
        for r in records {
            buf.push(r.at.0);
            buf.push(r.at.1);
            buf.push(u64::from(r.in_uav));
        }
        f(&buf)
    })
}

/// Encodes one command into the 1-byte tag consumed by `hoist_anchor` and `hoist_has_opens`.
/// - bit 0 (`0x01`): `skips_batch_check` (`ClearTarget`, `CopyMemory`)
/// - bit 1 (`0x02`): NOT transparent
/// - bit 2 (`0x04`): `BeginTarget` (also has bit 1 set)
/// - bit 3 (`0x08`): `opens` (draw, `BeginTarget`, `BeginQuery`)
#[inline]
fn hoist_tag(command: &Command) -> u8 {
    let mut tag = 0u8;
    let is_draw = crate::stream_opt::is_draw(command);
    let transparent = is_draw
        || crate::stream_opt::is_pure_state(command)
        || matches!(
            command,
            Command::ClearTarget { .. } | Command::BeginQuery { .. } | Command::EndQuery { .. }
        );
    if !transparent {
        tag |= 0x02;
    }
    if matches!(command, Command::ClearTarget { .. } | Command::CopyMemory(_)) {
        tag |= 0x01;
    }
    if matches!(command, Command::BeginTarget { .. }) {
        tag |= 0x04 | 0x08;
    } else if is_draw || matches!(command, Command::BeginQuery { .. }) {
        tag |= 0x08;
    }
    tag
}

/// Runs `f(tags, first_begin_target)` over reusable 1-byte command class tags.
pub(crate) fn with_hoist_tags<R>(commands: &[Command], f: impl FnOnce(&[u8], Option<usize>) -> R) -> R {
    HOIST_TAGS.with(|cell| {
        let mut tags = cell.borrow_mut();
        tags.clear();
        tags.reserve(commands.len());
        let mut first_bt = None;
        for (i, c) in commands.iter().enumerate() {
            let t = hoist_tag(c);
            if first_bt.is_none() && (t & 0x04) != 0 {
                first_bt = Some(i);
            }
            tags.push(t);
        }
        f(&tags, first_bt)
    })
}

/// Zero-allocation SPIR-V write-classification scan via Blood.
/// Returns `None` if the module's ID bound exceeds `MAX_SCRATCH_BOUND`.
pub(crate) fn spirv_writes(words: &[u32]) -> Option<(bool, bool)> {
    if words.len() >= 5 && words[0] == 0x0723_0203 {
        let bound = words[3] as usize;
        if bound > MAX_SCRATCH_BOUND {
            return None;
        }
        return WRITES_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if scratch.len() < bound {
                scratch.resize(bound.max(4096), 0);
            }
            bp::spirv_writes(words, &mut scratch)
        });
    }
    Some((true, true))
}
