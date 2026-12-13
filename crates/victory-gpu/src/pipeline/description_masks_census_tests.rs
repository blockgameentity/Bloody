use super::*;

/// A vertex-layout block (tail_end 0x11c) with `CB_TARGET_MASK` 44 bytes
/// before `tail_end` and `SPI_SHADER_COL_FORMAT`-like words 40 before.
const END: usize = 0x11c;
const TARGET_AT: usize = 44;
const FORMAT_AT: usize = 40;

fn block(target: u32, format: u32) -> Vec<u32> {
    let mut words = vec![0x8000_0000u32; 97];
    words[(END - 100) / 4] = 0x0070_07e7; // DB_DEPTH_CONTROL
    words[(END - TARGET_AT) / 4] = target;
    words[(END - FORMAT_AT) / 4] = format;
    // A word that is 0xf in every block: matches single-target programs only.
    words[(END - 52) / 4] = 0xf;
    words
}

/// The format word of a mask: `4` (FP16) in every written target's nibble.
fn format_of(mask: u32) -> u32 {
    (0..8).filter(|t| mask >> (4 * t) & 0xf != 0).fold(0, |f, t| f | 4 << (4 * t))
}

/// 96 single-target UI programs and 32 six-target G-buffer programs, every
/// channel, plus `overlays` G-buffer programs that keep RT0's alpha.
fn layout(overlays: usize) -> Layout {
    let mut layout = Layout::new(END);
    for _ in 0..96 {
        layout.add(&block(0xf, format_of(0xf)), 0xf);
    }
    for _ in 0..32 {
        layout.add(&block(0x00ff_ffff, format_of(0x00ff_ffff)), 0x00ff_ffff);
    }
    for _ in 0..overlays {
        layout.add(&block(0x00ff_fff7, format_of(0x00ff_ffff)), 0x00ff_ffff);
    }
    layout
}

#[test]
fn a_mask_that_sometimes_differs_from_the_shader_s_is_the_target_mask() {
    assert_eq!(layout(4).decide(false), Verdict::Proven { at: TARGET_AT, always_equal: false });
}

#[test]
fn a_mask_always_equal_to_the_shader_s_is_taken_but_flagged() {
    // The format word enables the same targets but never equals the mask; the
    // constant 0xf fails every multi-target program: only the mask qualifies.
    assert_eq!(layout(0).decide(false), Verdict::Proven { at: TARGET_AT, always_equal: true });
}

#[test]
fn a_copy_of_the_shader_mask_loses_to_the_word_that_differs() {
    let mut layout = Layout::new(END);
    let copy_at = 36;
    let mut add = |target: u32, mask: u32| {
        let mut words = block(target, format_of(mask));
        words[(END - copy_at) / 4] = mask;
        layout.add(&words, mask);
    };
    for _ in 0..96 {
        add(0xf, 0xf);
    }
    for _ in 0..30 {
        add(0x00ff_ffff, 0x00ff_ffff);
    }
    for _ in 0..4 {
        add(0x00ff_fff7, 0x00ff_ffff);
    }
    assert_eq!(layout.decide(false), Verdict::Proven { at: TARGET_AT, always_equal: false });
}

#[test]
fn two_words_that_differ_and_disagree_are_ambiguous() {
    let mut layout = Layout::new(END);
    let other_at = 36;
    for i in 0..128u32 {
        let mask = if i % 4 == 0 { 0x00ff_ffff } else { 0xf };
        let mut words = block(if i % 32 == 0 { mask & !0x8 } else { mask }, 0);
        words[(END - other_at) / 4] = if i % 32 == 16 { mask & !0x1 } else { mask };
        layout.add(&words, mask);
    }
    match layout.decide(false) {
        Verdict::Ambiguous(at) => assert_eq!(at, vec![TARGET_AT, other_at]),
        other => panic!("{other:?}"),
    }
}

#[test]
fn too_few_pairs_or_multi_target_programs_prove_nothing() {
    let mut layout = Layout::new(END);
    for _ in 0..200 {
        layout.add(&block(0xf, 0x4), 0xf);
    }
    // Single-target programs only: a constant 0xf would pass for a mask.
    assert_eq!(layout.decide(false), Verdict::Wait);
    assert_eq!(layout.decide(true), Verdict::Unproven);
    let mut small = Layout::new(END);
    for _ in 0..20 {
        small.add(&block(0x00ff_ffff, 0), 0x00ff_ffff);
    }
    assert_eq!(small.decide(false), Verdict::Wait);
}

#[test]
fn a_word_past_tail_end_is_never_taken() {
    let mut layout = Layout::new(END);
    for i in 0..128u32 {
        let mask = if i % 2 == 0 { 0x00ff_ffff } else { 0xf };
        let mut words = vec![0x8000_0000u32; 120];
        // Only in the variable part, behind the fixed section.
        words[100] = if i == 0 { 0x00ff_fff7 } else { mask };
        layout.add(&words, mask);
    }
    assert_eq!(layout.decide(true), Verdict::Unproven);
}

#[test]
fn the_census_decides_each_layout_on_its_own_and_once() {
    let mut census = Census::default();
    let mesh_end = 0x170;
    let mut proven = Vec::new();
    for i in 0..256u32 {
        let mask = if i % 3 == 0 { 0x00ff_ffff } else { 0xf };
        let target = if i % 50 == 7 { mask & !0x8 } else { mask };
        let (_, verdicts) = census.add(&block(target, 0), END, mask, false);
        proven.extend(verdicts);
        // The mesh layout keeps the mask 8 bytes further from its end.
        let mut mesh = vec![0x8000_0000u32; 120];
        mesh[(mesh_end - 52) / 4] = target;
        let (_, verdicts) = census.add(&mesh, mesh_end, mask, false);
        proven.extend(verdicts);
    }
    assert_eq!(
        proven,
        vec![
            (END, Verdict::Proven { at: TARGET_AT, always_equal: false }),
            (mesh_end, Verdict::Proven { at: 52, always_equal: false })
        ]
    );
    let summary = census.layouts[0].summary().join("\n");
    assert!(summary.contains(&format!("tail_end - {TARGET_AT}: equals CB_SHADER_MASK")), "{summary}");
}

#[test]
fn the_last_pair_settles_every_layout() {
    let mut census = Census::default();
    for _ in 0..10 {
        census.add(&block(0xf, 0), END, 0xf, false);
    }
    let (_, verdicts) = census.add(&vec![0u32; 120], 0x170, 0xf, true);
    assert_eq!(verdicts, vec![(END, Verdict::Unproven), (0x170, Verdict::Unproven)]);
}

#[test]
fn a_pixel_program_s_exports_give_its_shader_mask() {
    assert_eq!(shader_mask(b"not a container"), None);
    assert!(enables(0x00ff_fff7, 0x00ff_ffff));
    assert!(!enables(0x00ff_fff0, 0x00ff_ffff));
    assert!(enables(0xffff_ffff, 0xf));
}

/// The title's own G-buffer program (`PS_DeferredTextured_c5fd36bb`,
/// `01da722b7d53aea2`, drawn over mesh `e78e530c`) carries a six-target
/// `CB_SHADER_MASK`. Skipped where the archive is not installed.
#[test]
fn the_g_buffer_program_s_shader_mask_is_six_targets() {
    let path = std::env::var_os("VICTORY_SHADERS_RPF")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf".into());
    let Ok(file) = std::fs::File::open(&path) else { return };
    // SAFETY: a read-only title asset nothing writes during the test.
    let Ok(map) = (unsafe { memmap2::Mmap::map(&file) }) else { return };
    let record = victory_game::sgd5::record_at(&map, 0x885_d653).expect("PS_DeferredTextured_c5fd36bb at its record");
    let container = record.unpack().expect("the record unpacks");
    assert_eq!(victory_core::hash::hash(&container).to_hex()[..16].to_owned(), "01da722b7d53aea2");
    assert_eq!(shader_mask(&container), Some(0x00ff_ffff));
}

/// b21: 2044 vertex-layout pairs used up the one shared budget of 2048 at boot and the mesh layout (every
/// G-buffer pipeline) was never counted. A layout that used its own budget is done and says `Unproven`
/// without settling another layout, which keeps counting.
#[test]
fn a_full_layout_is_final_alone_and_the_others_keep_counting() {
    let mut census = Census::default();
    for _ in 0..10 {
        census.add(&block(0xf, 0), END, 0xf, false);
    }
    census.add(&vec![0u32; 120], 0x170, 0xf, false);
    census.taken.insert(END, MOST);
    assert!(census.layout_done(END));
    assert!(!census.layout_done(0x170));
    let (_, verdicts) = census.finish_layout(END);
    assert_eq!(verdicts, vec![(END, Verdict::Unproven)]);
    assert!(census.layout_done(END), "a settled layout takes no more pairs");
    assert!(census.finish_layout(END).1.is_empty(), "and is settled once");
    assert!(census.layouts[1].verdict.is_none(), "the mesh layout still waits for its pairs");
}
