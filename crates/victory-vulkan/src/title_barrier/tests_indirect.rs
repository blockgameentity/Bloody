//! `VICTORY_INDIRECT_READ_EXACT=1` with the rules that drop, narrow and move title barriers: the
//! recorder of `hb_live.rs` hands its stream to the same `IndirectExactTracker` calls as
//! `Stream::record_with`. What is held to: every write the barriers *with* their widening order before an
//! indirect record's read is still ordered before it.

use ash::vk::{self, Handle as _, PipelineBindPoint as Point, PipelineStageFlags2 as S};

use super::hb::ATTACHMENT;
use super::hb_live::{Rules, broken, record};
use super::tests_live::{Rng, Title, UAV, random};
use crate::command::indirect_widened;
use crate::stream::{ClearValue, Command};

/// The records are read by the commands themselves, not by clamp batches.
const EXACT: Rules = Rules { exact: true, clamp: false, ..Rules::NEW };

/// The writes `t`, recorded under `rules`, no longer orders before the read of an indirect record.
fn lost(t: &Title, rules: Rules) -> Vec<String> {
    let wide: Vec<Command> = t
        .commands
        .iter()
        .map(|c| match c {
            Command::Barrier(b) => Command::Barrier(b.iter().copied().map(indirect_widened).collect()),
            c => c.clone(),
        })
        .collect();
    let live = record(&t.commands, rules, usize::MAX);
    // (Orders between other pairs that only a chain through the widening gave are not the title's.)
    broken(&wide, &t.accesses, &t.records, &live).into_iter().filter(|l| l.contains("-> record of")).collect()
}

fn title() -> Title {
    let mut t = Title::default();
    t.bind(Point::COMPUTE, 5);
    t.bind(Point::GRAPHICS, 8);
    t
}

fn compute_to_compute(t: &mut Title) {
    t.barrier(S::COMPUTE_SHADER, UAV, S::COMPUTE_SHADER, UAV);
}

/// The stream loses the record's order when nothing is put back, and keeps it with the tracker.
fn kept_only_by_the_tracker(t: &Title) {
    for rules in [EXACT, Rules { exact: true, clamp: false, ..Rules::OLD }] {
        assert!(!lost(t, Rules { exact: false, ..rules }).is_empty(), "nothing to lose: {rules:?}");
        assert_eq!(lost(t, rules), Vec::<String>::new(), "{rules:?}");
    }
}

#[test]
fn a_clear_that_reopens_the_pass_brings_the_indirect_barrier() {
    let mut t = title();
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[], &[], None, false);
    t.dispatch(&[], &[0], false, None);
    compute_to_compute(&mut t);
    t.push(Command::ClearTarget {
        image: vk::Image::from_raw(ATTACHMENT),
        format: vk::Format::R8G8B8A8_UNORM,
        value: ClearValue::Color([0.0; 4]),
        area: None,
    });
    t.draw(ATTACHMENT, &[], &[], Some(0), false);
    t.push(Command::EndRendering);
    kept_only_by_the_tracker(&t);
}

#[test]
fn a_barrier_in_an_open_pass_is_not_dropped_as_covered_by_a_later_one() {
    let mut t = title();
    t.dispatch(&[], &[0], false, None);
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[], &[], None, false);
    compute_to_compute(&mut t);
    t.draw(ATTACHMENT, &[], &[], Some(0), false);
    t.push(Command::EndRendering);
    compute_to_compute(&mut t);
    t.dispatch(&[0], &[], false, None);
    kept_only_by_the_tracker(&t);
}

/// What the tracker puts in front of a pass splits no pass the widened stream keeps whole. (Both split this
/// one: the first barrier is dropped as covered by the second, which then has compute work to order.)
#[test]
fn an_ordered_record_ends_no_pass_of_its_own() {
    let mut t = title();
    t.dispatch(&[], &[0], false, None);
    compute_to_compute(&mut t);
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[], &[], None, false);
    compute_to_compute(&mut t);
    t.draw(ATTACHMENT, &[], &[], Some(0), false);
    t.push(Command::EndRendering);
    assert_eq!(lost(&t, EXACT), Vec::<String>::new());
    let shape = |exact: bool| -> Vec<Option<usize>> {
        let live = record(&t.commands, Rules { exact, ..EXACT }, usize::MAX);
        let work = |i: &super::hb::Item| if let super::hb::Item::Work(w) = i { Some(*w) } else { None };
        live.issued.items.iter().map(work).collect()
    };
    assert_eq!(shape(true), shape(false));
}

#[test]
fn random_streams_keep_every_record_ordered() {
    let mut rng = Rng(0x3c6e_f372_fe94_f82b);
    let mut without = 0;
    for n in 0..20_000 {
        let t = random(&mut rng, 1);
        let gone = lost(&t, EXACT);
        assert!(gone.is_empty(), "stream {n}: {gone:#?}");
        without += usize::from(!lost(&t, Rules { exact: false, ..EXACT }).is_empty());
    }
    assert!(without > 0, "no stream needs the tracker");
}
