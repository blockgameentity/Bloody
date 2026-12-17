//! Every dispatch of the dumped frame, in submission order (`frame-dump.txt`).
//!
//! The pass list says what was drawn; it says nothing of the compute work
//! between the passes. This keeps one record per `Dispatch` and
//! `DispatchIndirect` command of each submission (only while a dump is
//! requested): which submission and queue lane it went out on, the queue
//! value that submission got, the pipeline's name, and the workgroup counts.
//! An indirect dispatch prints the address its counts are read from and the
//! three words found there when the dump is written.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use parking_lot::Mutex;
use victory_vulkan::stream::{Command, Stream, handles};

// Inline constants are not table addresses. Keep them across present like the table
// snapshots, replacing or removing the entry every time the ring offset is reused.
type Constants = rustc_hash::FxHashMap<u64, Box<[u32]>>;
static SLOT1: Mutex<Option<Constants>> = Mutex::new(None);

pub(crate) fn record_constants(at: u32, words: Option<&[u32]>) {
    let mut slot = SLOT1.lock();
    let map = slot.get_or_insert_with(Constants::default);
    let at = u64::from(at);
    if let Some(words) = words {
        if map.len() >= super::MAX_SLOT4_ENTRIES && !map.contains_key(&at) {
            map.clear();
        }
        map.insert(at, words.into());
    } else {
        map.remove(&at);
    }
}

/// Records kept at most: a frame has a few thousand.
const MAX_RECORDS: usize = 32_768;

/// What a dispatch was asked to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum What {
    Direct([u32; 3]),
    Indirect { buffer: handles::Buffer, offset: u64 },
}

/// One dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    /// The submission it went out in (1-based, per process).
    pub seq: u64,
    /// `direct` or `compute`: the queue lane.
    pub lane: &'static str,
    pub pipeline_raw: u64,
    pub what: What,
    /// The parameter-ring offset of the root tables bound when it ran.
    pub param_offset: Option<u64>,
}

#[derive(Default)]
struct Log {
    seq: u64,
    records: Vec<Record>,
    /// Queue value each submission got.
    values: BTreeMap<u64, u64>,
}

static LOG: Mutex<Log> = Mutex::new(Log {
    seq: 0,
    records: Vec::new(),
    values: BTreeMap::new(),
});

/// The dispatches of `commands`, tracking the compute pipeline bound before
/// each.
pub(crate) fn collect(seq: u64, lane: &'static str, commands: &[Command], out: &mut Vec<Record>) {
    let mut bound = 0u64;
    let mut param_offset = None;
    for command in commands {
        match command {
            Command::PushDescriptorBuffer { offset, .. } => param_offset = Some(*offset),
            Command::BindDescriptorSets { dynamic_offsets, .. } => {
                if let Some(&off) = dynamic_offsets.first() {
                    param_offset = Some(u64::from(off));
                }
            }
            Command::BindPipeline { point, pipeline, .. }
                if *point == handles::compute() =>
            {
                bound = handles::pipeline_raw(*pipeline);
            }
            Command::Dispatch { x, y, z } => out.push(Record {
                seq,
                lane,
                pipeline_raw: bound,
                what: What::Direct([*x, *y, *z]),
                param_offset,
            }),
            Command::DispatchIndirect { buffer, offset } => out.push(Record {
                seq,
                lane,
                pipeline_raw: bound,
                what: What::Indirect { buffer: *buffer, offset: *offset },
                param_offset,
            }),
            _ => {}
        }
    }
}

/// Records the dispatches of a submission; returns its number (0: nothing
/// is being dumped).
pub(crate) fn record_streams(streams: &[Stream], lane: &'static str) -> u64 {
    if super::dump_path().is_none() {
        return 0;
    }
    let mut log = LOG.lock();
    log.seq += 1;
    let seq = log.seq;
    for stream in streams {
        collect(seq, lane, stream.commands(), &mut log.records);
    }
    let excess = log.records.len().saturating_sub(MAX_RECORDS);
    if excess > 0 {
        log.records.drain(..excess);
    }
    seq
}

/// Submission `seq` was given queue value `value`.
pub(crate) fn note_value(seq: u64, value: u64) {
    if seq == 0 {
        return;
    }
    let mut log = LOG.lock();
    if log.values.len() > 4096 {
        let floor = seq.saturating_sub(2048);
        log.values.retain(|s, _| *s >= floor);
    }
    log.values.insert(seq, value);
}

/// Takes the records and the values of their submissions.
pub(crate) fn take() -> (Vec<Record>, BTreeMap<u64, u64>) {
    let mut log = LOG.lock();
    (std::mem::take(&mut log.records), log.values.clone())
}

/// The three words at a host address, when all twelve bytes are readable.
fn read_words(address: u64) -> Option<[u32; 3]> {
    crate::resource::readable_end(address)
        .filter(|end| address + 12 <= *end)
        // SAFETY: the 12 bytes are readable; unaligned read of plain words.
        .map(|_| unsafe { (address as *const [u32; 3]).read_unaligned() })
}

/// One line for dispatch number `n`.
pub(crate) fn format_line(
    n: usize,
    rec: &Record,
    label: Option<&str>,
    value: Option<u64>,
    indirect: Option<(u64, Option<[u32; 3]>)>,
) -> String {
    let mut line = format!("  #{n} sub={} lane={}", rec.seq, rec.lane);
    match value {
        Some(v) => {
            let _ = write!(line, " tl={v}");
        }
        None => line.push_str(" tl=?"),
    }
    match label {
        Some(l) => {
            let _ = write!(line, " {l}");
        }
        None => {
            let _ = write!(line, " pipe:{:#x}", rec.pipeline_raw);
        }
    }
    match rec.what {
        What::Direct([x, y, z]) => {
            let _ = write!(line, " {x}x{y}x{z}");
        }
        What::Indirect { buffer, offset } => {
            let _ = write!(line, " indirect buf={:#x} off={offset:#x}", handles::buffer_raw(buffer));
            match indirect {
                Some((addr, Some([x, y, z]))) => {
                    let _ = write!(line, " addr={addr:#x} words=[{x},{y},{z}]");
                }
                Some((addr, None)) => {
                    let _ = write!(line, " addr={addr:#x} words=unreadable");
                }
                None => line.push_str(" addr=unknown"),
            }
        }
    }
    line.push('\n');
    line
}

/// The `dispatch order` section for the records taken at present.
pub(crate) fn format_section(
    records: &[Record],
    values: &BTreeMap<u64, u64>,
    tables: &rustc_hash::FxHashMap<u64, [u64; 3]>,
) -> String {
    let mut out = format!("dispatch order ({}):\n", records.len());
    for (n, rec) in records.iter().enumerate() {
        let label = super::pipeline_label(rec.pipeline_raw);
        let indirect = match rec.what {
            What::Indirect { buffer, offset } => crate::indirect_audit::host_addr_of(buffer, offset)
                .map(|addr| (addr, read_words(addr))),
            What::Direct(_) => None,
        };
        out.push_str(&format_line(n, rec, label.as_deref(), values.get(&rec.seq).copied(), indirect));
        if let Some(l) = label.as_deref() {
            let views = super::views::for_param(l, rec.param_offset, tables);
            out.push_str(&views);
            if !views.is_empty()
                && let Some(at) = rec.param_offset
                && let Some(words) = SLOT1.lock().as_ref().and_then(|m| m.get(&at))
            {
                let _ = writeln!(out, "      constants slot1={words:?}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::stream::Command;

    fn bind(raw: u64) -> Command {
        Command::BindPipeline {
            point: handles::compute(),
            pipeline: handles::pipeline(raw),
            layout: handles::no_layout(),
        }
    }

    #[test]
    fn dispatches_carry_the_compute_pipeline_bound_before_them() {
        let _serial = crate::test_serial::lock();
        let commands = vec![
            bind(0x11),
            Command::Dispatch { x: 4, y: 5, z: 1 },
            bind(0x22),
            Command::DispatchIndirect { buffer: handles::buffer(0x77), offset: 0x40 },
            Command::Dispatch { x: 1, y: 1, z: 1 },
        ];
        let mut out = Vec::new();
        collect(3, "compute", &commands, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!((out[0].pipeline_raw, out[0].what), (0x11, What::Direct([4, 5, 1])));
        assert_eq!(out[1].pipeline_raw, 0x22);
        assert!(matches!(out[1].what, What::Indirect { offset: 0x40, .. }));
        assert_eq!((out[2].pipeline_raw, out[2].seq, out[2].lane), (0x22, 3, "compute"));
    }

    #[test]
    fn lines_show_lane_value_label_and_counts() {
        let _serial = crate::test_serial::lock();
        let rec = Record { seq: 7, lane: "direct", pipeline_raw: 9, what: What::Direct([160, 90, 1]), param_offset: None };
        assert_eq!(
            format_line(2, &rec, Some("compute:CS_X"), Some(1234), None),
            "  #2 sub=7 lane=direct tl=1234 compute:CS_X 160x90x1\n"
        );
        let nameless = format_line(0, &rec, None, None, None);
        assert_eq!(nameless, "  #0 sub=7 lane=direct tl=? pipe:0x9 160x90x1\n");
    }

    #[test]
    fn indirect_lines_show_the_address_and_the_words_read() {
        let _serial = crate::test_serial::lock();
        let rec = Record {
            seq: 1,
            lane: "compute",
            pipeline_raw: 1,
            what: What::Indirect { buffer: handles::buffer(0), offset: 0x10 },
            param_offset: None,
        };
        let known = format_line(0, &rec, Some("c"), Some(5), Some((0xf000, Some([720, 1, 0]))));
        assert!(known.ends_with("off=0x10 addr=0xf000 words=[720,1,0]\n"), "{known}");
        assert!(format_line(0, &rec, None, None, None).ends_with("addr=unknown\n"));
        assert!(format_line(0, &rec, None, None, Some((0x10, None))).ends_with("words=unreadable\n"));
    }
}
