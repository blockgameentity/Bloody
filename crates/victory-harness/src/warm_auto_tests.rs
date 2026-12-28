use std::time::Duration;

use super::index::{with_translator, with_translator_in};
use super::translate::{over_ceiling, warm_jobs};
use super::*;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("victory-warm-auto-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const C1: &str = "hot-pipeline|c|40e9956a6e4ab26a";
const C2: &str = "hot-pipeline|c|5c2aea34de44d827";
const G1: &str = "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353";

fn os(a: &[&str]) -> Vec<std::ffi::OsString> {
    a.iter().map(Into::into).collect()
}

#[test]
fn selected_runs_are_an_ordered_union_and_bad_sources_fail() {
    let root = tmp("selected");
    let (a, b) = (root.join("a"), root.join("b"));
    let read = || crate::hot_pipelines::from_runs([b.clone(), a.clone(), b.clone()]);
    std::fs::create_dir_all(&a).unwrap();
    std::fs::write(a.join("hot-pipelines.txt"), format!("{C1}\n{G1}\n")).unwrap();
    assert!(read().is_err());
    std::fs::create_dir_all(&b).unwrap();
    for bad in ["", "not a token", "hot-pipeline|c|broken"] {
        std::fs::write(b.join("hot-pipelines.txt"), bad).unwrap();
        assert!(read().is_err());
    }
    std::fs::write(b.join("hot-pipelines.txt"), format!("{G1}\n{C2}\n{G1}\n")).unwrap();
    assert_eq!(read().unwrap(), vec![G1, C2, C1]);
    assert!(crate::hot_pipelines::from_runs([PathBuf::new()]).is_err());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn only_game_loading_commands_warm() {
    assert!(loads_game(&os(&["./victory", "run", "game.exe", "--execute"])));
    assert!(!loads_game(&os(&["./victory", "frames", "--for-seconds", "5"])));
    assert!(!loads_game(&os(&["./victory", "run", "game.exe"])));
}

#[test]
fn merge_is_newest_sibling_first_then_the_book_without_duplicates() {
    let base = tmp("merge");
    let (older, newer, out) = (base.join("a-old"), base.join("b-new"), base.join("c-out"));
    for d in [&older, &newer, &out] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(older.join("hot-pipelines.txt"), format!("{C1}\n{G1}\n")).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(newer.join("hot-pipelines.txt"), format!("{C2}\n{C1}\n")).unwrap();
    std::fs::write(out.join("hot-pipelines.txt"), "hot-pipeline|c|ffffffffffffffff\n").unwrap();
    let book = base.join("book.txt");
    std::fs::write(&book, format!("{G1}\nhot-pipeline|c|0123456789abcdef\n")).unwrap();
    let got = merged_tokens(&out, Some(&book));
    assert_eq!(got, vec![C2, C1, G1, "hot-pipeline|c|0123456789abcdef"], "own out dir is not a source");
    // update_book appends only what the book lacks.
    let run = base.join("run.txt");
    std::fs::write(&run, format!("{G1}\n{C2}\n")).unwrap();
    assert_eq!(update_book(&run, &book).unwrap(), 1);
    assert_eq!(update_book(&run, &book).unwrap(), 0);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn index_survives_growth_and_dies_on_replacement() {
    let dir = tmp("index");
    std::fs::create_dir_all(dir.join("compute")).unwrap();
    let mut gfx = vec![1u8; 64];
    gfx[..4].copy_from_slice(&[0x20, 0, 0, 0]);
    std::fs::write(dir.join("pipeline.cache"), &gfx).unwrap();
    std::fs::write(dir.join("compute/pipeline.cache"), vec![2u8; 64]).unwrap();
    let done: HashSet<String> = [C1.to_owned(), G1.to_owned()].into();
    save_index(&dir, &done, "t1").unwrap();
    assert_eq!(load_index(&dir, Some("t1")), done);
    // Another translator build (or one that could not be asked): nothing is trusted.
    assert!(load_index(&dir, Some("t2")).is_empty());
    assert!(load_index(&dir, None).is_empty());
    // The driver cache grew (a run wrote more): still valid.
    gfx.extend_from_slice(&[9u8; 100]);
    std::fs::write(dir.join("pipeline.cache"), &gfx).unwrap();
    assert_eq!(load_index(&dir, Some("t1")), done);
    // Shrunk (purged and rebuilt small): the pipelines are not in it any more.
    std::fs::write(dir.join("pipeline.cache"), &gfx[..40]).unwrap();
    assert!(load_index(&dir, Some("t1")).is_empty());
    // A different driver's header: invalid too.
    std::fs::write(dir.join("pipeline.cache"), vec![7u8; 500]).unwrap();
    assert!(load_index(&dir, Some("t1")).is_empty());
    // No cache file at all where there was one.
    std::fs::remove_file(dir.join("compute/pipeline.cache")).unwrap();
    assert!(load_index(&dir, Some("t1")).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_empty_private_cache_is_seeded_from_the_shared_one_once() {
    let base = tmp("seed");
    let (shared, private) = (base.join("shared"), base.join("private"));
    std::fs::create_dir_all(shared.join("compute")).unwrap();
    std::fs::write(shared.join("pipeline.cache"), vec![3u8; 4096]).unwrap();
    std::fs::write(shared.join("compute/pipeline.cache"), vec![4u8; 2048]).unwrap();
    std::fs::write(shared.join("compute/too-big.txt"), "deadbeefdeadbeef\n").unwrap();
    let said = seed_cache(&shared, &private).unwrap().unwrap();
    assert!(said.contains("3 files"), "{said}");
    assert_eq!(std::fs::read(private.join("compute/too-big.txt")).unwrap(), b"deadbeefdeadbeef\n");
    assert_eq!(std::fs::metadata(private.join("pipeline.cache")).unwrap().len(), 4096);
    // Already holding a cache: left alone. Same dir: nothing to do.
    assert_eq!(seed_cache(&shared, &private).unwrap(), None);
    assert_eq!(seed_cache(&shared, &shared).unwrap(), None);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn translates_summary_line_parses_and_the_report_line_reads() {
    let line = "pipelines     812 asked, 790 built into the driver cache, 9 refused, 13 missing a shader; 241 s";
    assert_eq!(parse_build_line(line), Some((812, 790, 9, 13)));
    assert_eq!(parse_build_line("pipelines     3000 recorded in hot-pipelines.txt"), None);
    let s = Summary { built: 790, cached: 2200, refused: 9, missing: 0, seconds: 241.4, note: None, slowest: vec![] };
    assert_eq!(s.line(), "warm          790 built, 2200 already cached, 9 refused, 241 s");
    assert!(s.json().contains("\"cached\":2200"));
    assert_eq!(hashes_of_token(G1), vec!["5fdfc8d9993a7b3b", "a65d3d1c7388e353"]);
    assert_eq!(hashes_of_token(C1), vec!["40e9956a6e4ab26a"]);
}

#[test]
fn warm_threads_and_ceiling_follow_max_rss() {
    assert_eq!(warm_jobs(24, 16384), 21);
    assert_eq!(warm_jobs(28, 20480), 26);
    assert_eq!(warm_jobs(8, 16384), 8);
    assert_eq!(warm_jobs(24, 100), 1);
    assert_eq!(warm_jobs(24, 0), 24);
    assert!(over_ceiling(17 << 30, 16384));
    assert!(!over_ceiling(16 << 30, 16384));
    assert!(!over_ceiling(99 << 30, 0));
}

#[test]
fn slow_compiles_parse_and_print_with_names() {
    assert_eq!(parse_slow_line("pipelines     slow 12345 ms compute:ffdf73bddb63bc03"), Some((12345, "compute:ffdf73bddb63bc03".to_owned())));
    assert_eq!(
        parse_slow_line("pipelines     slow 80 ms vertex:aa+pixel:bb"),
        Some((80, "vertex:aa+pixel:bb".to_owned()))
    );
    assert_eq!(parse_slow_line("pipelines     5 asked"), None);
    let s = Summary { built: 3, slowest: vec![(900, "compute:ffdf73bddb63bc03(CS_X)".into()), (5, "compute:11".into())], seconds: 12.0, ..Summary::default() };
    let lines = s.slow_lines();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("warm slow     #1 ") && lines[0].contains("900 ms") && lines[0].contains("CS_X"), "{lines:?}");
    assert!(s.json().contains("\"slowest\":[{\"ms\":900,\"what\":\"compute:ffdf73bddb63bc03(CS_X)\"}"), "{}", s.json());
}

#[test]
fn index_survives_a_save_that_moves_the_header_data_length() {
    // Our cache files carry their data length at bytes 20..28: every save that grew the
    // cache changed the "header", and the index of the 32-byte reader died with it.
    let dir = tmp("index-len");
    std::fs::create_dir_all(dir.join("compute")).unwrap();
    let file = |len: u64| {
        let mut b = b"VICTORIA".to_vec();
        b.extend_from_slice(&1u32.to_ne_bytes());
        b.extend_from_slice(&0x65e7_a3ea_1d04_a3b1u64.to_ne_bytes());
        b.extend_from_slice(&len.to_ne_bytes());
        b.extend_from_slice(&[0x20, 0, 0, 0, 1, 0, 0, 0, 0xde, 0x10, 0, 0]);
        b.resize(28 + len as usize, 0x5a);
        b
    };
    std::fs::write(dir.join("pipeline.cache"), file(64)).unwrap();
    std::fs::write(dir.join("compute/pipeline.cache"), file(256)).unwrap();
    let done: HashSet<String> = [C1.to_owned()].into();
    save_index(&dir, &done, "t1").unwrap();
    std::fs::write(dir.join("pipeline.cache"), file(640)).unwrap();
    std::fs::write(dir.join("compute/pipeline.cache"), file(2560)).unwrap();
    assert_eq!(load_index(&dir, Some("t1")), done);
    std::fs::write(dir.join("compute/pipeline.cache"), file(100)).unwrap();
    assert!(load_index(&dir, Some("t1")).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_binary_store_side_gets_its_own_index_and_a_linked_store() {
    let side = |v: &str| vec![("VICTORY_PIPELINE_STORE".to_owned(), v.to_owned())];
    // The soak's own env may say either; a side's word wins.
    assert!(index_name(&side("binary")).ends_with(".binary.idx"));
    assert!(!index_name(&side("cache")).ends_with(".binary.idx"));
    assert_ne!(index_name(&side("binary")), index_name(&side("cache")));

    let base = tmp("seed-binaries");
    let (shared, private) = (base.join("shared"), base.join("private"));
    let store = shared.join("binaries");
    let entry = store.join("aa".repeat(16)).join("cc").join("cc895b8b25afc054.bin");
    std::fs::create_dir_all(entry.parent().unwrap()).unwrap();
    std::fs::write(&entry, b"an entry").unwrap();
    std::fs::write(entry.with_file_name(".tmp-1-0"), b"half").unwrap();
    std::fs::write(store.join("store.id"), "aa".repeat(16) + "\n").unwrap();
    // A binary index keyed to that store.
    let done: HashSet<String> = [C1.to_owned()].into();
    save_index_named(&shared, &done, "t1", "warm-built.binary.idx").unwrap();
    std::fs::write(shared.join("pipeline.cache"), vec![3u8; 4096]).unwrap();

    let said = seed_binaries(&shared, &private).unwrap().unwrap();
    assert!(said.contains("2 files"), "{said}");
    let linked = private.join("binaries").join(entry.strip_prefix(&store).unwrap());
    assert_eq!(std::fs::read(&linked).unwrap(), b"an entry");
    assert!(!linked.with_file_name(".tmp-1-0").exists(), "staging files stay behind");
    assert!(!private.join("pipeline.cache").exists(), "the cache files are not needed");
    assert_eq!(load_index_named(&private, Some("t1"), "warm-built.binary.idx"), done, "the index holds over the link");
    // Already seeded: left alone.
    assert_eq!(seed_binaries(&shared, &private).unwrap(), None);
    // The binary index does not hold for the cache files.
    std::fs::copy(shared.join("warm-built.binary.idx"), shared.join("warm-built.idx")).unwrap();
    assert!(load_index_named(&shared, Some("t1"), "warm-built.idx").is_empty());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn canonical_pairs_collapse_suffixes_stay_distinct_and_book_is_append_only() {
    let base = tmp("canonical");
    let (older, newer, out) = (base.join("a-old"), base.join("b-new"), base.join("c-out"));
    for d in [&older, &newer, &out] {
        std::fs::create_dir_all(d).unwrap();
    }
    let g_fwd = "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353";
    let g_rev = "hot-pipeline|g|97|-|3|-|pixel:a65d3d1c7388e353,vertex:5fdfc8d9993a7b3b";
    let m_fwd = "hot-pipeline|g|43,37|130|4|-|mesh:fcdf658700000000,pixel:39d834b100000000";
    let m_rev = "hot-pipeline|g|43,37|130|4|-|pixel:39d834b100000000,mesh:fcdf658700000000";
    let m_dual = format!("{m_rev}|dual");
    let m_quad = format!("{m_rev}|quad:5");
    let m_blend = format!("{m_rev}|blend:alpha");
    let unknown = "unparseable-future-entry|foo|bar";

    std::fs::write(older.join("hot-pipelines.txt"), format!("{g_fwd}\n{m_fwd}\n{m_blend}\n")).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(newer.join("hot-pipelines.txt"), format!("{g_rev}\n{m_dual}\n{unknown}\n")).unwrap();

    let book = base.join("book.txt");
    let initial_book = format!("{m_rev}\n{m_fwd}\n{m_quad}\n{unknown}");
    std::fs::write(&book, &initial_book).unwrap();

    let merged = merged_tokens(&out, Some(&book));
    assert_eq!(
        merged,
        vec![
            g_fwd.to_owned(),
            format!("{m_fwd}|dual"),
            unknown.to_owned(),
            m_fwd.to_owned(),
            format!("{m_fwd}|blend:alpha"),
            format!("{m_fwd}|quad:5"),
        ]
    );

    // Updating the book with already-present pairs (opposite order) or unknown lines changes nothing.
    let same_run = base.join("same.txt");
    std::fs::write(&same_run, format!("{m_fwd}\n{m_rev}\n{m_quad}\n{unknown}\n")).unwrap();
    assert_eq!(update_book(&same_run, &book).unwrap(), 0);
    assert_eq!(std::fs::read_to_string(&book).unwrap(), initial_book, "book must stay untouched");

    // Appending new lines preserves every existing byte verbatim (including reversed pair & dup).
    let add_run = base.join("add.txt");
    std::fs::write(&add_run, format!("{m_fwd}\n{g_rev}\n{m_blend}\n")).unwrap();
    assert_eq!(update_book(&add_run, &book).unwrap(), 2);
    assert_eq!(
        std::fs::read_to_string(&book).unwrap(),
        format!("{initial_book}\n{g_fwd}\n{m_fwd}|blend:alpha\n")
    );

    // Explicit VICTORY_WARM_RUNS collapses reversed pairs in first-seen order.
    std::fs::write(newer.join("hot-pipelines.txt"), format!("{g_rev}\n{m_dual}\n")).unwrap();
    assert_eq!(
        crate::hot_pipelines::from_runs([newer, older]).unwrap(),
        vec![
            g_fwd.to_owned(),
            format!("{m_fwd}|dual"),
            m_fwd.to_owned(),
            format!("{m_fwd}|blend:alpha"),
        ]
    );

    // warm-built.idx written with pixel-first entries matches canonical lookups and keeps suffixes distinct.
    let cache = base.join("cache");
    std::fs::create_dir_all(cache.join("compute")).unwrap();
    std::fs::write(cache.join("pipeline.cache"), vec![1u8; 64]).unwrap();
    std::fs::write(cache.join("compute/pipeline.cache"), vec![2u8; 64]).unwrap();
    let raw_done: HashSet<String> = [g_rev.to_owned(), m_dual.clone(), unknown.to_owned()].into();
    save_index(&cache, &raw_done, "t1").unwrap();
    let loaded = load_index(&cache, Some("t1"));
    assert!(loaded.contains(g_fwd));
    assert!(loaded.contains(&format!("{m_fwd}|dual")));
    assert!(!loaded.contains(m_fwd));
    assert!(loaded.contains(unknown));
    // Also check a hand-written non-canonical index on disk.
    let id = with_translator(&identity(&cache), "t1");
    std::fs::write(cache.join(INDEX), format!("identity {id}\n{m_rev}\n{m_blend}\n{unknown}\n")).unwrap();
    let loaded = load_index(&cache, Some("t1"));
    assert!(loaded.contains(m_fwd));
    assert!(loaded.contains(&format!("{m_fwd}|blend:alpha")));
    assert!(!loaded.contains(&format!("{m_fwd}|dual")));
    assert!(loaded.contains(unknown));
    let _ = std::fs::remove_dir_all(&base);
}


/// `wg_fold`'s push range changed every pipeline's layout under an unchanged translator: an index of the layout
/// before it says "built" for pipelines the next load would compile cold.
#[test]
fn an_index_of_the_layout_before_the_fold_push_range_is_dropped() {
    let dir = tmp("index-state");
    let done: HashSet<String> = [C1.to_owned()].into();
    save_index(&dir, &done, "t1").unwrap();
    assert_eq!(load_index(&dir, Some("t1")), done);
    let path = dir.join(INDEX);
    let now = std::fs::read_to_string(&path).unwrap();
    let old = now.replace(victory_vulkan::cache_identity::STATE_VERSION, "warm-state-2");
    assert_ne!(now, old, "the index names a state version after warm-state-2");
    std::fs::write(&path, old).unwrap();
    assert!(load_index(&dir, Some("t1")).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A soak started with another `VICTORY_WG_FOLD*` found "all in the built index" and ran without its siblings.
#[test]
fn an_index_is_true_for_one_fold_setting_only() {
    let under = |set: &[(&str, &str)]| {
        with_translator_in("ab:100 -", "t1", |name| set.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned()))
    };
    let plain = under(&[]);
    assert!(identity_holds(&plain, &under(&[("VICTORY_WG_FOLD", "1"), ("VICTORY_WG_FOLD_MAX_KIB", "512"), ("VICTORY_WG_FOLD_SUBGROUP", "0")])));
    let others = [
        under(&[("VICTORY_WG_FOLD", "0")]),
        under(&[("VICTORY_WG_FOLD", "128")]),
        under(&[("VICTORY_WG_FOLD_MAX_KIB", "2048")]),
        under(&[("VICTORY_WG_FOLD_SUBGROUP", "1")]),
        under(&[("VICTORY_WG_FOLD_V2", "1")]),
    ];
    for (i, other) in others.iter().enumerate() {
        assert!(!identity_holds(&plain, other), "{other}");
        assert!(!identity_holds(other, &plain), "{other}");
        assert!(others[..i].iter().all(|o| !identity_holds(o, other)), "{other}");
    }
    assert_eq!(under(&[("VICTORY_WG_FOLD", "0"), ("VICTORY_WG_FOLD_MAX_KIB", "9")]), others[0], "off has no siblings to differ in");
}

/// An index written before the fold was recorded does not say which siblings it holds.
#[test]
fn an_index_that_names_no_fold_is_dropped() {
    let dir = tmp("index-fold");
    let done: HashSet<String> = [C1.to_owned()].into();
    save_index(&dir, &done, "t1").unwrap();
    assert_eq!(load_index(&dir, Some("t1")), done);
    let path = dir.join(INDEX);
    let now = std::fs::read_to_string(&path).unwrap();
    let (identity, rest) = now.split_once('\n').unwrap();
    let old = identity.split(' ').filter(|w| !w.starts_with("wg-fold=")).collect::<Vec<_>>().join(" ");
    assert_ne!(identity, old);
    std::fs::write(&path, format!("{old}\n{rest}")).unwrap();
    assert!(load_index(&dir, Some("t1")).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `scripts/warmd` signs a finished pass by itself: it takes the first `warm-state-N` of `cache_identity.rs` and the
/// switches it lists by name (`--key-vars` prints translation switches only).
#[test]
fn warmd_signs_the_state_version_and_the_layout_switches() {
    let source = include_str!("../../victory-vulkan/src/cache_identity.rs");
    let at = source.find("warm-state-").unwrap();
    assert!(source[at..].starts_with(&format!("{}\"", victory_vulkan::cache_identity::STATE_VERSION)));
    let warmd = include_str!("../../../scripts/warmd");
    let keyed = warmd.lines().find(|l| l.trim_start().starts_with("keyed=")).unwrap();
    let named = keyed.split_once("for v in ").unwrap().1.split_once("$(").unwrap().0;
    let named: Vec<&str> = named.split_whitespace().collect();
    let fold = ["VICTORY_WG_FOLD", "VICTORY_WG_FOLD_MAX_KIB", "VICTORY_WG_FOLD_SUBGROUP", "VICTORY_WG_FOLD_V2"];
    assert_eq!(named[0], "VICTORY_QUAD_MASK_DYNAMIC");
    assert_eq!(named[1..5], fold);
    assert_eq!(named[5..], ["VICTORY_DRAW_STATS"]);
    assert!(named.iter().all(|v| PIPELINE_VARS.contains(v)), "an A/B side splits its warm by the same switches");
    assert!(warmd.lines().any(|l| l.trim_start().starts_with("sig=") && l.contains("$sv") && l.contains("$keyed")));
}

#[test]
fn an_arm_of_an_in_run_ab_warms_only_the_pipelines_that_hold_a_listed_hash() {
    let masked = "hot-pipeline|g|97|126|3|-|mesh:af41f5f825a9a42f,pixel:a65d3d1c7388e353|quad:5";
    let all: Vec<String> = [C1, G1, C2, masked].iter().map(|s| (*s).to_owned()).collect();
    let hashes: Vec<String> = ["a65d3d1c", "5c2aea34de44d827", "deadbeef00000000"].iter().map(|s| (*s).to_owned()).collect();
    let (kept, unseen) = tokens_with(all, &hashes);
    assert_eq!(kept, [G1, C2, masked], "by either stage, by the first digits, a masked twin by its source");
    assert_eq!(unseen, ["deadbeef00000000"]);
}
