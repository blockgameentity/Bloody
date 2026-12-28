//! The store's decisions on the CPU: no driver, closures in its place.

use std::cell::RefCell;

use ash::vk::Handle as _;

use super::*;
use victory_pipeline::{Binary, Corrupt};

#[test]
fn the_switch_names_the_store_and_cache_stays_the_default() {
    let env = |store: Option<&str>, legacy: Option<&str>| {
        binary_wanted_in(|name| match name {
            "VICTORY_PIPELINE_STORE" => store.map(str::to_owned),
            "VICTORY_PIPELINE_BINARIES" => legacy.map(str::to_owned),
            _ => None,
        })
    };
    assert!(!env(None, None), "cache is the default");
    assert!(!env(Some("cache"), None));
    assert!(!env(Some(""), None));
    assert!(env(Some("binary"), None));
    assert!(env(Some(" binary\n"), None));
    assert!(env(None, Some("1")), "the old name");
    assert!(!env(None, Some("0")));
    assert!(!env(Some("cache"), Some("1")), "the new name wins");
}

#[test]
fn the_store_lives_beside_the_cache_files() {
    let dir = Path::new("/somewhere/vulkan-pipelines");
    assert_eq!(store_dir(dir), dir.join("binaries"));
}

#[test]
fn capture_keeps_every_flag_and_adds_capture() {
    let base = vk::PipelineCreateFlags::LIBRARY_KHR | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
    let flags = capture_flags(base);
    assert!(flags.contains(vk::PipelineCreateFlags2::CAPTURE_DATA_KHR));
    assert!(flags.contains(vk::PipelineCreateFlags2::LIBRARY_KHR));
    assert!(flags.contains(vk::PipelineCreateFlags2::DESCRIPTOR_BUFFER_EXT));
}

const IMPORTED: *const c_void = 0x5678usize as *const c_void;
const ORIGINAL: *const c_void = 0x1234usize as *const c_void;
const CAPTURE: *const c_void = 0x9abcusize as *const c_void;

fn entry() -> Entry {
    Entry { pipeline_key: vec![7; 20], binaries: vec![Binary { key: vec![1; 32], data: b"code".to_vec() }] }
}

fn pipe(n: u64) -> Vec<vk::Pipeline> {
    vec![vk::Pipeline::from_raw(n)]
}

/// What happened, in order, for one create through [`flow`].
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Import,
    Forget,
    Make(usize, bool),
    Export,
    Publish,
    Release,
}

struct Case {
    lookup: Lookup,
    import_ok: bool,
    capture_ok: bool,
    export_ok: bool,
}

type RunOut = (Result<(Vec<vk::Pipeline>, Outcome), String>, Vec<Step>, Stats);

fn run(case: Case) -> RunOut {
    let steps = RefCell::new(Vec::new());
    let stats = Stats::default();
    let Case { lookup, import_ok, capture_ok, export_ok } = case;
    let mut make = |chain: *const c_void, cached: bool| {
        steps.borrow_mut().push(Step::Make(chain as usize, cached));
        match chain {
            c if c == CAPTURE && !capture_ok => Err("capture refused".to_owned()),
            c if c == IMPORTED && !import_ok => Err("import refused".to_owned()),
            c if c == IMPORTED => Ok(pipe(1)),
            c if c == CAPTURE => Ok(pipe(2)),
            _ => Ok(pipe(3)),
        }
    };
    let result = flow(
        lookup,
        &stats,
        |_, make| {
            steps.borrow_mut().push(Step::Import);
            make(IMPORTED, false)
        },
        || steps.borrow_mut().push(Step::Forget),
        |capture| capture(CAPTURE),
        |_| {
            steps.borrow_mut().push(Step::Export);
            if export_ok { Ok(entry()) } else { Err("export refused".to_owned()) }
        },
        |_| {
            steps.borrow_mut().push(Step::Publish);
            Ok(true)
        },
        |_| steps.borrow_mut().push(Step::Release),
        &mut make,
        ORIGINAL,
    );
    (result, steps.into_inner(), stats)
}

#[test]
fn a_hit_is_imported_with_no_cache_and_nothing_compiles() {
    let (result, steps, stats) =
        run(Case { lookup: Lookup::Hit(entry()), import_ok: true, capture_ok: true, export_ok: true });
    assert_eq!(result, Ok((pipe(1), Outcome::Hit)));
    assert_eq!(steps, vec![Step::Import, Step::Make(IMPORTED as usize, false)]);
    assert_eq!(stats.hits.load(Relaxed), 1);
    assert_eq!(stats.bytes_read.load(Relaxed), 4);
    assert_eq!(stats.misses.load(Relaxed), 0);
}

#[test]
fn a_miss_compiles_with_capture_publishes_and_releases() {
    let (result, steps, stats) = run(Case { lookup: Lookup::Miss, import_ok: true, capture_ok: true, export_ok: true });
    assert_eq!(result, Ok((pipe(2), Outcome::Published)));
    assert_eq!(steps, vec![Step::Make(CAPTURE as usize, false), Step::Export, Step::Release, Step::Publish]);
    assert_eq!((stats.misses.load(Relaxed), stats.published.load(Relaxed)), (1, 1));
}

#[test]
fn a_refused_import_forgets_the_entry_and_recaptures() {
    let (result, steps, stats) =
        run(Case { lookup: Lookup::Hit(entry()), import_ok: false, capture_ok: true, export_ok: true });
    assert_eq!(result, Ok((pipe(2), Outcome::Published)));
    assert_eq!(
        steps,
        vec![
            Step::Import,
            Step::Make(IMPORTED as usize, false),
            Step::Forget,
            Step::Make(CAPTURE as usize, false),
            Step::Export,
            Step::Release,
            Step::Publish
        ]
    );
    assert_eq!(stats.import_failed.load(Relaxed), 1);
}

#[test]
fn a_transient_refusal_is_told_from_a_bad_binary() {
    assert!(transient("vkCreateGraphicsPipelines: An unknown error has occurred, due to an implementation or application bug"));
    assert!(transient("vkCreatePipelineBinariesKHR (import): VK_ERROR_UNKNOWN"));
    assert!(transient("vkCreateGraphicsPipelines: A host memory allocation has failed"));
    assert!(!transient("import refused"));
    assert!(!transient("vkCreatePipelineBinariesKHR (import): VK_ERROR_INCOMPATIBLE_DRIVER"));
}

#[test]
fn a_transient_import_refusal_keeps_the_entry_and_compiles_plainly() {
    let steps = RefCell::new(Vec::new());
    let stats = Stats::default();
    let mut make = |chain: *const c_void, cached: bool| {
        steps.borrow_mut().push(Step::Make(chain as usize, cached));
        if chain == IMPORTED { Err("vkCreateGraphicsPipelines: An unknown error has occurred".to_owned()) } else { Ok(pipe(3)) }
    };
    let result = flow(
        Lookup::Hit(entry()),
        &stats,
        |_, make| {
            steps.borrow_mut().push(Step::Import);
            make(IMPORTED, false)
        },
        || steps.borrow_mut().push(Step::Forget),
        |capture| capture(CAPTURE),
        |_| Ok(entry()),
        |_| Ok(true),
        |_| {},
        &mut make,
        ORIGINAL,
    );
    assert_eq!(result, Ok((pipe(3), Outcome::Plain)));
    assert_eq!(
        steps.into_inner(),
        vec![Step::Import, Step::Make(IMPORTED as usize, false), Step::Make(ORIGINAL as usize, true)],
        "no Forget, no capture: the stored binary stays"
    );
    assert_eq!((stats.import_failed.load(Relaxed), stats.import_transient.load(Relaxed)), (1, 1));
    assert_eq!(stats.misses.load(Relaxed), 0);
}

#[test]
fn a_corrupt_entry_counts_and_recaptures() {
    let (result, _, stats) = run(Case {
        lookup: Lookup::Corrupt(Corrupt::Checksum),
        import_ok: true,
        capture_ok: true,
        export_ok: true,
    });
    assert_eq!(result, Ok((pipe(2), Outcome::Published)));
    assert_eq!((stats.corrupt.load(Relaxed), stats.misses.load(Relaxed)), (1, 1));
}

#[test]
fn a_transient_capture_refusal_is_asked_again_and_then_published() {
    let steps = RefCell::new(Vec::new());
    let stats = Stats::default();
    let mut calls = 0;
    let mut make = |chain: *const c_void, cached: bool| {
        steps.borrow_mut().push(Step::Make(chain as usize, cached));
        calls += 1;
        if calls == 1 { Err("vkCreateGraphicsPipelines: An unknown error has occurred".to_owned()) } else { Ok(pipe(2)) }
    };
    let result = flow(
        Lookup::Miss,
        &stats,
        |_, _| unreachable!("a miss"),
        || {},
        |capture| capture(CAPTURE),
        |_| Ok(entry()),
        |_| Ok(true),
        |_| steps.borrow_mut().push(Step::Release),
        &mut make,
        ORIGINAL,
    );
    assert_eq!(result, Ok((pipe(2), Outcome::Published)));
    assert_eq!(stats.capture_retried.load(Relaxed), 1);
    assert_eq!(stats.capture_failed.load(Relaxed), 0);
}

#[test]
fn a_refused_capture_compiles_plainly_with_the_cache_allowed() {
    let (result, steps, stats) = run(Case { lookup: Lookup::Miss, import_ok: true, capture_ok: false, export_ok: true });
    assert_eq!(result, Ok((pipe(3), Outcome::Plain)));
    assert_eq!(steps, vec![Step::Make(CAPTURE as usize, false), Step::Make(ORIGINAL as usize, true)]);
    assert_eq!(stats.capture_failed.load(Relaxed), 1);
}

#[test]
fn a_refused_export_keeps_the_pipeline_and_still_releases() {
    let (result, steps, stats) = run(Case { lookup: Lookup::Miss, import_ok: true, capture_ok: true, export_ok: false });
    assert_eq!(result, Ok((pipe(2), Outcome::CapturedOnly)));
    assert_eq!(steps, vec![Step::Make(CAPTURE as usize, false), Step::Export, Step::Release]);
    assert_eq!(stats.export_failed.load(Relaxed), 1);
}

#[test]
fn a_key_round_trips_through_the_vulkan_struct() {
    let key = import::key_of(&[9; 32]);
    assert_eq!(key.key_size, 32);
    assert_eq!(&key.key[..], &[9; 32][..]);
    let short = import::key_of(&[1, 2, 3]);
    assert_eq!((short.key_size, &short.key[..3]), (3, &[1u8, 2, 3][..]));
}

#[test]
fn store_only_is_scoped_to_the_closure_and_the_miss_flag_is_taken_once() {
    assert!(!STORE_ONLY.get());
    let inside = store_only(|| {
        STORE_MISS.set(true);
        STORE_ONLY.get()
    });
    assert!(inside && !STORE_ONLY.get(), "set inside, restored after");
    assert!(take_store_miss(), "the miss is reported");
    assert!(!take_store_miss(), "and cleared by the read");
    // Nested scopes restore the outer one.
    store_only(|| {
        store_only(|| assert!(STORE_ONLY.get()));
        assert!(STORE_ONLY.get());
    });
    assert!(!STORE_ONLY.get());
}

#[test]
fn pipeline_key_validates_bounds_and_derefs_to_slice() {
    let raw = import::key_of(&[0x5a; 16]);
    let key = import::PipelineKey::from_vk(&raw).expect("valid 16-byte key");
    assert_eq!(&*key, &[0x5a; 16][..]);

    let empty = vk::PipelineBinaryKeyKHR { key_size: 0, ..Default::default() };
    assert!(import::PipelineKey::from_vk(&empty).is_err());

    let too_large = vk::PipelineBinaryKeyKHR {
        key_size: (vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR + 1) as u32,
        ..Default::default()
    };
    assert!(import::PipelineKey::from_vk(&too_large).is_err());
}

#[test]
fn transient_matches_ascii_case_insensitively_without_allocating() {
    assert!(transient("DRIVER: An UnKnOwN ErRoR happened"));
    assert!(transient("vkCreatePipelineBinariesKHR: error_unknown"));
    assert!(transient("OUT_OF_DEVICE_MEMORY"));
    assert!(transient("Out_Of_Host_Memory"));
    assert!(transient("ALLOCATION HAS FAILED"));
    assert!(!transient(""));
    assert!(!transient("short"));
    assert!(!transient("VK_ERROR_FORMAT_NOT_SUPPORTED"));
}
