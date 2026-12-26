use victory_shader::native::{ComputeIo, HwStage, RootParam, StageIo, UsedResource};
use victory_vulkan::indirect_clamp::precise::{DispatchHint, WriteSet, Writers};

use super::*;

const S_ENDPGM: u32 = 0xBF81_0000;
/// The high halves of the two table addresses: s_mov_b32 s9, 0; s_mov_b32 s11, 0.
const HIGH: [u32; 2] = [0xBE89_0380, 0xBE8B_0380];
/// No offset register (`null`) in a scalar load's second word; s12 there.
const NO_REG: u32 = 0xFA00_0000;
const S12: u32 = 12 << 25;

/// s_load_dwordx4 s[4:7], s[8:9], `offset` + `reg`; buffer_store_dword v1, s[4:7]: root 1.
fn store_root1(offset: u32, reg: u32) -> [u32; 4] {
    [0xF408_0104, reg | offset, 0xE070_0000, 0x8001_0100]
}

/// The same through s[12:15] and s[10:11]: root 0.
fn store_root0(offset: u32) -> [u32; 4] {
    [0xF408_0305, NO_REG | offset, 0xE070_0000, 0x8003_0100]
}

/// A compute program with root 1 in s8 and root 0 in s10, naming a UAV at each `(user data, slot)`.
fn program(body: &[&[u32]], uavs: &[(u8, u32)]) -> NativeProgram {
    let param = |user_data, slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let mut words = HIGH.to_vec();
    for b in body {
        words.extend_from_slice(b);
    }
    words.push(S_ENDPGM);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![param(8, 1), param(10, 0)],
        used: uavs
            .iter()
            .map(|&(user_data, slot)| UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: slot * 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data,
                slot: u8::from(user_data == 8),
            })
            .collect(),
        io: StageIo::Cs(ComputeIo { rsrc2: 13 << 1 | 1 << 7, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn stores_through_fixed_slots_of_two_tables_are_proved() {
    let p = program(&[&store_root1(0xe0, NO_REG), &store_root0(0x1dc0)], &[(8, 7), (10, 238)]);
    assert_eq!(prove(&p), Ok(vec![Uav { root: 0, slot: 238 }, Uav { root: 1, slot: 7 }]));
}

#[test]
fn a_store_the_list_or_the_tracer_cannot_place_is_no_proof() {
    let named = [(8, 7), (10, 238)];
    let deep = store_root0(0x1dc0);
    for (what, body) in [
        ("a slot no UAV is named at", store_root1(0x100, NO_REG)),
        ("the second half of a slot", store_root1(0xf0, NO_REG)),
        ("an indexed slot of an array", store_root1(0xe0, S12)),
    ] {
        // `Code`: the tracer itself may refuse the descriptor.
        let got = prove(&program(&[&body, &deep], &named));
        assert!(matches!(got, Err(Unproved::Unplaced | Unproved::Code)), "{what}: {got:?}");
    }
    // global_store_dword v[0:1], v2: through a pointer.
    let got = prove(&program(&[&deep, &[0xDC70_8000, 0x007D_0200]], &named));
    assert!(matches!(got, Err(Unproved::Pointer | Unproved::Code)), "{got:?}");
}

#[test]
fn a_uav_that_is_no_table_entry_is_no_proof() {
    for root in [RootType::ResourceHeap, RootType::Descriptor, RootType::Other(9)] {
        let mut p = program(&[&store_root0(0x1dc0)], &[(10, 238), (8, 7)]);
        assert!(prove(&p).is_ok());
        p.used[1].root = root;
        assert_eq!(prove(&p), Err(Unproved::NotTable), "{root:?}");
    }
    assert_eq!(prove(&program(&[], &[])), Err(Unproved::NoTable));
}

#[test]
fn a_descriptor_joined_from_nothing_or_from_one_unnamed_slot_is_no_proof() {
    let p = program(&[&store_root0(0x1dc0)], &[(10, 238)]);
    let named = BTreeSet::from([Uav { root: 0, slot: 238 }]);
    let address = |offset| victory_shader::resource::Address { param: 1, offset, dynamic: None, register: None };
    let scalar = [((0, 0), address(0x1dc0)), ((0, 1), address(0x1de0))];
    let load = |i| Source::Loaded { load: (0, i), first: 0 };
    let phi = |args| Source::Phi { block: 1, args };
    assert!(all_named(&phi(vec![load(0), load(0)]), &scalar, &p, &named));
    assert!(!all_named(&phi(vec![load(0), load(1)]), &scalar, &p, &named), "one path writes slot 239");
    assert!(!all_named(&phi(vec![load(0), load(2)]), &scalar, &p, &named), "one path has no address");
    assert!(!all_named(&phi(vec![]), &scalar, &p, &named), "no path");
}

#[test]
fn every_refusal_has_a_counter() {
    assert_eq!(Why::Aliased as usize + 1, REASONS.len());
    assert_eq!(REASONS[Why::PagesUnknown as usize], "pages_unknown");
    assert_eq!(Unproved::Pointer as usize + 1, UNPROVED_REASONS.len());
}

#[test]
fn the_switch_and_an_arm_of_the_in_run_test_decide_apart() {
    let mode = |vars: &[(&str, &str)]| Mode::of(|k| vars.iter().find(|v| v.0 == k).map(|v| v.1.to_owned()));
    let m = |on, prove, uncounted| Mode { on, prove, uncounted };
    const DEEP: &str = "VICTORY_PRECISE_DEEP";
    let arms = (victory_core::ab::SWITCHES_ENV, "VICTORY_PRECISE_DEEP=1");
    assert_eq!(mode(&[]), m(false, false, false));
    assert_eq!(mode(&[(DEEP, "0")]), m(false, false, false));
    assert_eq!(mode(&[(DEEP, "1")]), m(true, true, false));
    assert_eq!(mode(&[(DEEP, "2")]), m(true, true, true));
    assert_eq!(mode(&[arms]), m(false, true, false), "proved, but off until an arm says on");
    for block in ["VICTORY_ROOTS_GLOBAL", "VICTORY_XMEM_ALIAS_ASYNC"] {
        assert_eq!(mode(&[(DEEP, "2"), arms, (block, "1")]), Mode::default(), "{block}");
    }
}

#[test]
fn a_missing_length_is_taken_only_when_asked_and_a_told_one_always_holds() {
    let missing = std::cell::Cell::new(false);
    assert_eq!(length(None, false, &missing), None);
    assert_eq!((length(Some(40), true, &missing), missing.get()), (Some(40), false));
    assert_eq!((length(None, true, &missing), missing.get()), (Some(u64::MAX), true));

    let (far, near) = (table(41), table(41));
    let ((a, ra), (b, rb)) = (buffer(0x4000), buffer(0x2000));
    far.put(40, View::Unordered(a, 0, None));
    near.put(7, View::Unordered(b, 0, None));
    let roots = [(1, near.at), (0, far.at)];
    let ask = |told: Option<u64>| resolve(&DEEP, &roots, |_| length(told, true, &missing), |_| Ok(()));
    assert_eq!(ask(None), Ok(vec![ra, rb]));
    assert_eq!(ask(Some(40)), Err(Why::PastCount), "a table known to be shorter");
    // SAFETY: the generation word of the record just written, in this test's own table.
    unsafe { *((far.slot(40) + 8) as *mut u32) += 1 };
    assert_eq!(ask(None), Err(Why::NoView), "every other check stands");
}

/// A table of `n` empty slots in memory of its own.
struct Table {
    _memory: Vec<u8>,
    at: u64,
}

fn table(n: usize) -> Table {
    let mut memory = vec![0u8; (n + 1) * 32];
    let at = (memory.as_mut_ptr() as u64).next_multiple_of(32);
    Table { _memory: memory, at }
}

impl Table {
    fn slot(&self, i: u32) -> u64 {
        self.at + u64::from(i) * 32
    }

    fn put(&self, i: u32, view: View) {
        crate::descriptor::test_record(self.slot(i), view);
    }
}

fn buffer(width: u64) -> (usize, Range) {
    let b = crate::resource::test_buffer(width);
    let (at, len) = crate::resource::buffer_bytes(b).unwrap();
    (b as usize, (at as u64, len))
}

const DEEP: [Uav; 2] = [Uav { root: 0, slot: 40 }, Uav { root: 1, slot: 7 }];

fn ask(roots: &[(u32, u64)], count: Option<u64>) -> Result<Vec<Range>, Why> {
    resolve(&DEEP, roots, |_| count, |_| Ok(()))
}

#[test]
fn every_slot_resolved_names_the_buffers_and_the_counter() {
    let (far, near) = (table(41), table(41));
    let ((a, ra), (b, rb), (c, rc)) = (buffer(0x4000), buffer(0x2000), buffer(0x100));
    far.put(40, View::Unordered(a, 0, None));
    near.put(7, View::Unordered(b, c, None));
    let roots = [(1, near.at), (0, far.at)];
    assert_eq!(ask(&roots, Some(41)), Ok(vec![ra, rb, rc]));

    assert_eq!(ask(&roots[..1], Some(41)), Err(Why::Root));
    assert_eq!(ask(&roots, None), Err(Why::NoCount));
    assert_eq!(ask(&roots, Some(40)), Err(Why::PastCount));
    assert_eq!(ask(&[(0, 0x2_0000), roots[0]], Some(41)), Err(Why::Unreadable));
    let aliased = |r: Range| if r == rc { Err(Why::Aliased) } else { Ok(()) };
    assert_eq!(resolve(&DEEP, &roots, |_| Some(41), aliased), Err(Why::Aliased));
}

#[test]
fn a_slot_that_names_no_whole_live_buffer_is_refused() {
    let (far, near) = (table(41), table(41));
    let ((a, _), (b, _)) = (buffer(0x4000), buffer(0x2000));
    let roots = [(0, far.at), (1, near.at)];
    near.put(7, View::Unordered(b, 0, None));
    assert_eq!(ask(&roots, Some(41)), Err(Why::NoView), "an empty slot");

    far.put(40, View::Unordered(a, 0, None));
    assert!(ask(&roots, Some(41)).is_ok());
    // SAFETY: the generation word of the record just written, in this test's own table.
    unsafe { *((far.slot(40) + 8) as *mut u32) += 1 };
    assert_eq!(ask(&roots, Some(41)), Err(Why::NoView), "a record of a view that is gone");

    // Structured, 16 bytes an element: 0x400 of them fill the buffer.
    let words = |first: u32, count: u32| [0, 1, first, 0, count, 16, 0, 0, 0, 0];
    let mut placed = ([0u32; 14], [0u32; 16]);
    (placed.0[0], placed.0[4]) = (1, 0x4000);
    placed.1[..10].copy_from_slice(&words(0, 0x400));
    (placed.1[10], placed.1[11]) = (0x4000_0000, 0x7);
    let mut counted = placed;
    counted.1[6] = 0x80;
    let mut texture = placed;
    texture.0[0] = 3;
    for (want, v) in [
        (None, View::Unordered(a, 0, Some(words(0, 0x400)))),
        (Some(Why::Extent), View::Unordered(a, 0, Some(words(1, 0x400)))),
        (Some(Why::NotBuffer), View::Unordered(0, 0, None)),
        (Some(Why::NotBuffer), View::Shader(a, None)),
        (Some(Why::NotBuffer), View::Constant(0x7_4000_0000, 256)),
        (None, View::Placed(true, placed.0, placed.1)),
        (Some(Why::NotBuffer), View::Placed(false, placed.0, placed.1)),
        (Some(Why::NotBuffer), View::Placed(true, texture.0, texture.1)),
        (Some(Why::Counter), View::Placed(true, counted.0, counted.1)),
    ] {
        far.put(40, v.clone());
        assert_eq!(ask(&roots, Some(41)).err(), want, "{v:?}");
    }
}

#[test]
fn a_range_is_alone_only_when_the_books_say_so_for_all_of_it() {
    let range: Range = (0x70_0000_0100, 0x2_0000);
    let says = |answer: Option<bool>| {
        move |va: u64, len: u64| {
            assert_eq!((va, len), range, "the whole range is asked for");
            answer
        }
    };
    assert_eq!(alone(range, says(Some(true))), Ok(()));
    assert_eq!(alone(range, says(Some(false))), Err(Why::Aliased));
    assert_eq!(alone(range, says(None)), Err(Why::PagesUnknown), "a hole, foreign memory or no books");
    assert_eq!(alone((range.0, MOST + 1), |_, _| Some(true)), Err(Why::TooLong));
}

/// The race of the first version: it asked the books for the pages, then again for their other addresses. The
/// remaps between two asks here never leave the range alone, yet each ask alone looks harmless to one half.
#[test]
fn a_remap_during_the_check_cannot_make_a_range_alone() {
    // The books' states in turn: the page shown twice, unmapped, shown twice ...
    let asked = std::cell::Cell::new(0u32);
    let look = |_: u64, _: u64| {
        asked.set(asked.get() + 1);
        (asked.get() % 2 == 1).then_some(false)
    };
    assert_eq!(alone((0x70_0000_0000, 0x1_0000), look), Err(Why::Aliased));
    assert_eq!(asked.get(), 1, "one answer, of one state");
    assert_eq!(alone((0x70_0000_0000, 0x1_0000), look), Err(Why::PagesUnknown));
    assert_eq!(asked.get(), 2);
}

/// Refused on the real path (no fill said how long the table is): a heap writer, counted, never an exact set.
#[test]
fn a_dispatch_whose_set_is_not_exact_stays_a_heap_writer() {
    let _serial = crate::test_serial::lock();
    if !super::super::enabled() {
        return;
    }
    let list = 0x7f20usize;
    let far = table(41);
    far.put(40, View::Unordered(buffer(0x4000).0, 0, None));
    crate::list::roots::set_for(list as crate::object::This, true, 0, far.at, true);
    let uavs: &'static [Uav] = &[Uav { root: 0, slot: 40 }];
    let prog = crate::dispatch_access::Prog { ok: false, root_uav: true };
    let proof: &'static Proof = Box::leak(Box::new(Proof::of(Some(uavs.to_vec()))));
    let info = super::super::Info { class: Class::Deep(proof), root_uav: false };
    super::super::set_bound(list, &(info, Arc::from("test_deep"), prog));
    // With `=2` the length is not asked for; no books in a unit test know the buffer's pages then.
    let why = if mode().uncounted { Why::PagesUnknown } else { Why::NoCount } as usize;
    let before = (WHY[why].get(), KNOWN.get());
    assert!(resolved(list, uavs).is_none());
    assert_eq!((WHY[why].get(), KNOWN.get()), (before.0 + 1, before.1));
    let Some(victory_vulkan::stream::Command::DispatchHint(hint)) = super::super::hint(list, None) else {
        panic!("a hint is made");
    };
    if super::super::bound_on() {
        assert!(matches!(hint.writes, WriteSet::Heap(_)), "{:?}", hint.writes);
    } else {
        assert_eq!(hint.writes, WriteSet::Unknown);
    }
    crate::list::roots::clear_list(list as crate::object::This);
}

/// Not proved yet, or refused: never an exact set (an empty one would say the dispatch writes nothing).
#[test]
fn a_program_without_a_proof_has_no_exact_set() {
    let pending = Proof::default();
    assert!(pending.0.get().is_none());
    assert!(writes(0x7f21, &pending).is_none());
    assert!(writes(0x7f21, &Proof::of(None)).is_none());
}

/// The proof made off the recording thread is the one [`prove`] gives.
#[test]
fn the_worker_settles_a_proof() {
    let good = program(&[&store_root1(0xe0, NO_REG), &store_root0(0x1dc0)], &[(8, 7), (10, 238)]);
    let want = Some(vec![Uav { root: 0, slot: 238 }, Uav { root: 1, slot: 7 }]);
    let proof: &'static Proof = Box::leak(Box::default());
    worker::ask(good, proof);
    let began = std::time::Instant::now();
    while proof.0.get().is_none() && began.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(proof.0.get(), Some(&want));
}

#[test]
fn a_run_of_deep_writers_splits_only_where_one_writes_a_later_record() {
    const RECORDS: u64 = 0x73_aaa4_7200;
    let record = |k: u64| (RECORDS + k * 32, 12);
    let split_at = |hit: Option<u64>| -> Vec<u64> {
        let mut span = Writers::default();
        let mut splits = Vec::new();
        for k in 0..52 {
            let mut ranges = vec![(0x74_0000_0000, 0x10000), (0x75_0000_0000 + k * 0x1000, 0x1000)];
            if hit == Some(k) {
                ranges.push(record(k + 1));
            }
            let hint = DispatchHint {
                writes: WriteSet::Deep(ranges.into()),
                args: Some(record(k)),
                args_in_uav: true,
                access: None,
            };
            if span.conflicts(Some(&hint)) {
                splits.push(k);
                span.clear();
            }
            span.note(true, Some(&hint));
        }
        splits
    };
    assert!(split_at(None).is_empty());
    assert_eq!(split_at(Some(20)), vec![21]);
}

/// Which archive programs the proof takes, without a device: `VICTORY_DEEP_CENSUS=<shaders.rpf>`, with
/// `VICTORY_DEEP_CENSUS_HASHES=<h1,h2>` for the programs to name (default: PreRenderSprite, which must be proved).
#[test]
fn archive_programs_are_proved() {
    let Some(rpf) = std::env::var_os("VICTORY_DEEP_CENSUS") else { return };
    let list = std::env::var("VICTORY_DEEP_CENSUS_HASHES").unwrap_or_else(|_| SPRITE.to_owned());
    let wanted = list.split(',').map(str::to_owned).collect();
    let found = crate::framereplay::retranslate::containers(std::path::Path::new(&rpf), &wanted).unwrap();
    for hash in &wanted {
        let Some(bytes) = found.get(hash) else {
            println!("{hash}: not in the archive");
            continue;
        };
        let c = victory_shader::Container::parse(bytes).unwrap();
        let part = c.part(victory_shader::FourCC::DXIL).unwrap();
        let programs = victory_shader::native::native_programs(part.data).unwrap();
        for p in programs.iter().filter(|p| p.stage == HwStage::Cs) {
            let got = prove(p);
            println!("{hash}: {got:?}");
            if hash == SPRITE {
                let near = (7..=11).map(|slot| Uav { root: 1, slot });
                let all: Vec<_> = std::iter::once(Uav { root: 0, slot: 238 }).chain(near).collect();
                assert_eq!(got, Ok(all));
            }
        }
    }
}

/// `ptfx_CS_PreRenderSprite`.
const SPRITE: &str = "8301c3dac2f4a732";

#[test]
fn how_a_program_writes_is_read_from_its_code() {
    use stores::{How, how};
    let slots = [(1, 7), (0, 238), (0, 3)];
    let p = program(&[&store_root1(0xe0, NO_REG), &store_root0(0x1dc0)], &[(8, 7), (10, 238), (10, 3)]);
    assert_eq!(how(&p, &slots), [How::Dwords, How::Dwords, How::Never]);
    // buffer_store_dwordx2 (0x1d) in place of buffer_store_dword (0x1c).
    let mut wide = store_root0(0x1dc0);
    wide[2] = 0xE074_0000;
    let p = program(&[&store_root1(0xe0, NO_REG), &wide], &[(8, 7), (10, 238)]);
    let got = how(&p, &slots);
    assert_eq!((got[0], got[1]), (How::Dwords, How::Any));
    // One write at a slot nobody knows may go through any of them.
    let p = program(&[&store_root1(0xe0, S12)], &[(8, 7), (10, 238)]);
    assert_eq!(how(&p, &slots), [How::Any; 3]);
}
