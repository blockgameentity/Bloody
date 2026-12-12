use super::*;

const MIB: u64 = 1 << 20;
const G: u64 = GRANULE;
const POOL: u64 = 0xf0_86c0_0000;

#[test]
fn only_a_write_or_a_title_read_sends_a_chunk_home() {
    use Answer::*;
    let d = TitleReads::Demote;
    assert_eq!(answer(true, false, true, d), Snapshot, "our own reader: snapshot");
    assert_eq!(answer(true, true, true, d), Demote, "our own write (a DirectStorage copy): the bytes must reach VRAM");
    assert_eq!(answer(true, false, false, d), Demote, "a title read, by default");
    assert_eq!(answer(true, false, false, TitleReads::Snapshot), Snapshot);
    assert_eq!(answer(true, true, false, TitleReads::Snapshot), Demote, "a title write always");
    assert_eq!(answer(false, false, true, d), Demote, "no context: taken as a write");
    assert_eq!(parse_title_reads(Some("snapshot")), TitleReads::Snapshot);
    assert_eq!(parse_title_reads(Some("1")), TitleReads::Demote);
    assert_eq!(parse_title_reads(None), TitleReads::Demote);
}

/// Chunk (7, 4 MiB) of 1 MiB; view A shows chunk granules 0..8 contiguously, view B shows granule
/// 3 then granule 9 (an alias that is not contiguous in the backing).
fn book() -> Book<u32> {
    let mut b: Book<u32> = Book::default();
    let key = (7, 4 * MIB);
    b.insert(key, 1, MIB);
    let fresh = b.add_views_at(key, &[(POOL, 8 * G, 4 * MIB), (POOL + 64 * G, G, 4 * MIB + 3 * G), (POOL + 65 * G, G, 4 * MIB + 9 * G)]);
    assert_eq!(fresh, vec![(POOL, 8 * G), (POOL + 64 * G, 2 * G)]);
    b
}

#[test]
fn a_read_snapshots_the_contiguous_stretch_of_its_view_only() {
    let b = book();
    let s = b.snapshot_span(POOL + 2 * G + 100, 32).unwrap();
    assert_eq!(s, Snap { key: (7, 4 * MIB), va: POOL + 2 * G, off: 2 * G, len: 6 * G }, "to the end of the view");
    assert_eq!(b.snapshot_span(POOL, 3).unwrap().len, 3 * G, "bounded");
    // The alias: one granule each, the backing offsets do not continue.
    assert_eq!(b.snapshot_span(POOL + 64 * G, 32).unwrap(), Snap { key: (7, 4 * MIB), va: POOL + 64 * G, off: 3 * G, len: G });
    assert_eq!(b.snapshot_span(POOL + 65 * G, 32).unwrap().off, 9 * G);
    assert!(b.snapshot_span(POOL + 40 * G, 32).is_none(), "not a protected view");
}

#[test]
fn a_snapshot_is_rearmed_and_cleared_when_its_chunk_goes() {
    let mut b = book();
    let s = b.snapshot_span(POOL + 2 * G, 2).unwrap();
    b.note_snapshot(&s);
    assert!(b.is_snapshot(POOL + 3 * G) && !b.is_snapshot(POOL + 4 * G));
    assert!(b.snapshot_span(POOL + 2 * G, 8).is_none(), "already readable");
    assert_eq!(b.snapshot_span(POOL + G, 8).unwrap().len, G, "a stretch stops at a readable granule");
    assert_eq!(b.take_snaps(), vec![(POOL + 2 * G, 2 * G)], "re-armed once a second");
    assert!(!b.is_snapshot(POOL + 2 * G));
    // A remap and a demotion forget snapshots with the views.
    let s = b.snapshot_span(POOL, 8).unwrap();
    b.note_snapshot(&s);
    b.drop_views_in(POOL, POOL + G);
    assert!(!b.is_snapshot(POOL) && b.is_snapshot(POOL + G));
    let mut m = 0;
    for key in b.dead(&|_| true) {
        let _ = b.take(key);
        m += 1;
    }
    assert_eq!(m, 1);
    assert!(b.take_snaps().is_empty() && b.snapshot_span(POOL + G, 8).is_none());
}

/// The first live run's culprit shape: DirectStorage decodes 64 KiB destinations straight into pool
/// addresses. A writer asks `owns_any` first and writes through the backing; the bytes then go to
/// every chunk they overlap, once per chunk (not once per alias).
#[test]
fn bytes_written_through_the_backing_reach_each_chunk_once() {
    let mut b = book();
    b.insert((7, 5 * MIB), 2, MIB);
    assert!(b.owns_any(POOL + 3 * G, 1) && b.owns_any(POOL - 10, 20) && !b.owns_any(POOL + 8 * G, G));
    // A write across the boundary of the two chunks of backing 7.
    let parts = b.overlapping(7, 5 * MIB - G, 2 * G);
    assert_eq!(parts, vec![((7, 4 * MIB), MIB - G, G), ((7, 5 * MIB), 0, G)]);
    assert_eq!(b.overlapping(7, 4 * MIB + 3 * G, 100), vec![((7, 4 * MIB), 3 * G, 100)]);
    assert!(b.overlapping(7, 0, MIB).is_empty() && b.overlapping(8, 4 * MIB, MIB).is_empty());
}

#[test]
fn a_view_without_a_known_offset_is_never_snapshotted() {
    let mut b: Book<u32> = Book::default();
    b.insert((7, 0), 1, MIB);
    b.add_views((7, 0), &[(POOL, 2 * G)]);
    assert!(b.snapshot_span(POOL, 8).is_none(), "the fault demotes instead");
}
