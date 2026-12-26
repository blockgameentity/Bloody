//! Trimmed excerpts of `target/loop/world-warm2` (a windowed world load that
//! presented black: G-buffer 87%, lighting 9.3%, composite 0%).

use super::*;

const MD: &str = "# Offscreen Pass Targets (frame 7710)

| #N | addr | WxH | format | shaders | non-zero % | min/max luma | NaN / Inf / neg | PNG |
|---:|---|---|---|---|---:|---|---|---|
| #5 | `0x20066c70800` | 128x128 | `R16G16B16A16_SFLOAT` | vertex:3f94614c19050113(vs_fullscreen_quad)+pixel:b2beb9f6795bd0eb(ps_sky_paraboloid_reflection) | 45.54% | 0.000..0.008 | 0 / 0 / 0 | `a.png` |
| #6 | `0x20066c75800` | 2560x1440 | `R8G8B8A8_SRGB` | mesh:d34877051e6c688d(MSNC_VS_TransformSkinD)+pixel:8424e87879ebe15c(PS_DeferredTextured) | 87.22% | 0.000..1.000 | 0 / 0 / - | `b.png` |
| #81 | `0x200016c0000` | 2560x1440 | `R16G16B16A16_SFLOAT` | - | 9.27% | 0.000..0.213 | 8 / 0 / 0 | `c.png` |
| #100 | `0x200683ea800` | 2560x1440 | `R16G16B16A16_SFLOAT` | vertex:534658e436504df3(VS_Blit)+rect:+pixel:28fad37cd7040dc5(PS_BlitColourAndDepth) | 9.67% | 0.000..0.213 | 0 / 0 / 0 | `d.png` |
| #102 | `0x200683ea000` | 2560x1440 | `R16G16B16A16_SFLOAT` | vertex:b79db56547ed4ff6(VS_TiledHairBlur)+pixel:72c42ad7aac31a1f(PS_SingleDrawBlurLow) | 2.41% | 0.000..1.000 | 0 / 0 / 263 | `e.png` |
| #127 | `0x2006a43c000` | 2560x1440 | `A2B10G10R10_UNORM` | vertex:d0d412510c3a637d(VS_Blit)+rect:+pixel:7ab8b6968e97cdd5(PS_BlitColour) | 0.00% | 0.000..0.000 | 0 / 0 / - | `f.png` |
| #131 | `0x2006a49a000` | 1280x720 | `A2B10G10R10_UNORM` | vertex:c280097ea531cab1(VS_BlurFilter)+pixel:1ac3287381e88e40(PS_GaussianPyramidAnalysis) | 0.00% | 0.000..0.000 | 0 / 0 / - | `g.png` |
| #140 | `0x200683a7800` | 3840x2160 | `R8G8B8A8_UNORM` | vertex:e78a0063f37fe68e(VS_BlitWorld)+pixel:68671a41478a5282(PS_BlitDiffuse) | 0.00% | 0.000..0.000 | 0 / 0 / - | `h.png` |
";

const DUMP: &str = "frame=7711 shown=0x20083320800 passes=108 draws=2741 dispatches=2176
dispatch order (2176):
  #331 sub=15820 lane=direct tl=15820 compute:f545e05984ef26d5(vfx_triangleClip:CS_DefragHeap_ProcessFreeRequests) 1x1x1
  #332 sub=15820 lane=direct tl=15820 pipe:0x0 1x1x1
  #892 sub=15822 lane=direct tl=15822 pipe:0x0 4x1x1
pass #0: target=0x200595ff800 2560x1440 fmts=[83] depth=Some((130, Some(2199047120896))) clear=[0.00,0.00,0.00,1.00] depth_test=Some(true) depth_write=Some(true) depth_cmp=GREATER_OR_EQUAL stencil_test=Some(true) stencil_cmp=ALWAYS cull=none writes=[f] blend=[0] clear_ds=(Some(0.0),Some(7)) draws=1
  order: 7ab8x1
  1x draw(6x1) param=+2603008 rc4=[0x189d0b48,0x2d9aad0] vertex:d0d412510c3a637d(VS_Blit)+rect:+pixel:7ab8b6968e97cdd5(PS_BlitColour) topo=17 state=dynamic
pass #1: target=unknown 2560x1440 fmts=[] depth=Some((130, Some(2199047120896))) clear=[0.00,0.00,0.00,1.00] depth_test=Some(true) depth_write=Some(true) depth_cmp=GREATER_OR_EQUAL stencil_test=Some(true) stencil_cmp=ALWAYS cull=none writes=[] blend=[] draws=206
  order: ?x206
  [INDIRECT AUDIT] draw_mesh_indirect nonzero=0/204 (0.0%) addr=0xf32d501c20 sample=[0,1,1] producer=cs:c112edc0eb599dcb(avgLuminanceCompute:ComputeLuxCompressionInfo) compiled
  3x draw_mesh_indirect(1x1) param=+4349952 rc4=[0x10056093,0x2f4be30] mesh:5a2f03dced040456(MS_VS_PedTransformPreSkinD_PositionOnly) topo=4 state=dynamic
pass #107: target=0x20083320800 3840x2160 fmts=[37] depth=None clear=[0.00,0.00,0.00,1.00] depth_test=Some(false) depth_write=Some(false) depth_cmp=LESS_OR_EQUAL stencil_test=Some(false) stencil_cmp=ALWAYS cull=none writes=[f] blend=[1] draws=1 [PRESENTED]
  order: 3311x1
  1x draw(3x1) param=+6467584 vertex:26de5b61e0038b84(sga_dr_vs_pos_color_tex)+rect:+pixel:331104cb50a9654b(default_ps_tex) topo=17 state=dynamic link=optimized
";

const LOG_OLD: &str = "2026 INFO victory_gpu::pipeline::counters: compile queue depth frame=7706 queued=0 pending_binds=6044 fast=0 lighting=0 graphics=0 giant=0 compute=0 bigcompute=0 giantcompute=0
2026 INFO victory_gpu::pipeline::unbound: a title pipeline binds as no pipeline site=\"set_pipeline\" why=\"still being made on a worker (async compiling)\" stages=[pixel 7638ef47ca974229, mesh 0eef6c957b18b114] distinct=1
2026 INFO victory_gpu::pipeline::unbound: a title pipeline binds as no pipeline site=\"set_pipeline\" why=\"refused: translation or pipeline creation failed\" stages=[pixel 8424e87879ebe15c, mesh d34877051e6c688d] distinct=2
2026 INFO victory_gpu::pipeline::unbound: binds of no pipeline so far total=4096 distinct=630 by_reason={(\"set_pipeline\", \"still being made on a worker (async compiling)\"): 4031}
";

fn names() -> HashMap<String, String> {
    let mut n = parse::names_in(DUMP);
    n.extend(parse::names_in(MD));
    n.insert("7638ef47ca974229".into(), "PS_DeferredTextured_Foliage".into());
    n.insert("0eef6c957b18b114".into(), "MS_VS_Grass".into());
    n
}

#[test]
fn passes_md_and_dump_parse() {
    let (frame, rows) = parse::passes_md(MD);
    assert_eq!((frame, rows.len()), (Some(7710), 8));
    assert_eq!((rows[5].idx, rows[5].w, rows[5].h), (127, 2560, 1440));
    let d = parse::frame_dump(DUMP);
    assert_eq!((d.frame, d.passes.len(), d.null_dispatches), (Some(7711), 3, 2));
    assert!(d.passes[2].presented && !d.passes[0].presented);
    assert_eq!(d.passes[1].audits.len(), 1);
    assert!(d.passes[1].audits[0].zero() && d.passes[1].audits[0].compiled);
    assert_eq!(d.passes[0].depth_cmp, "GREATER_OR_EQUAL");
}

#[test]
fn first_empty_pass_is_the_composite_with_content_upstream() {
    let b = Blocker::build(Some(MD), Some(DUMP), Some(LOG_OLD), &names(), None);
    // 128x128 and 1280x720 targets are not on the chain.
    let ids: Vec<usize> = b.chain.iter().map(|l| l.row.idx).collect();
    assert_eq!(ids, vec![6, 81, 100, 102, 127, 140]);
    assert_eq!(b.first_empty.map(|i| b.chain[i].row.idx), Some(127));
    assert_eq!(b.chain[4].draws, Some(1));
    let why = b.why.reasons.join(" | ");
    assert!(why.contains("all 1 draws have pipelines"), "{why}");
    assert!(why.contains("#102") && why.contains("2.41%"), "{why}");
    assert!(why.contains("inside this pass"), "{why}");
    assert!(b.presented.as_deref().unwrap().contains("pass #107 3840x2160"));
    assert_eq!(b.unbound_dispatches, 2);
    let text = b.lines().join("\n");
    assert!(text.contains(">> #127"), "{text}");
    assert!(b.json().contains("\"first_empty\":127"));
}

#[test]
fn dropped_draws_name_the_family_and_pending_or_refused() {
    let log = "2026 INFO x: a title pipeline binds as no pipeline site=\"set_pipeline\" why=\"still being made on a worker (async compiling)\" stages=[vertex d0d412510c3a637d, pixel 7ab8b6968e97cdd5] distinct=1\n";
    let b = Blocker::build(Some(MD), Some(DUMP), Some(log), &names(), None);
    let why = b.why.reasons.join(" | ");
    assert!(why.contains("1 of 1 draws dropped for no pipeline, pending compile: PS_BlitColour x1"), "{why}");
}

#[test]
fn empty_gbuffer_blames_zero_indirect_args() {
    // Nothing ever drew: the first chain link is the empty one.
    let md = MD.replace("87.22%", "0.00%").replace("9.27%", "0.00%").replace("9.67%", "0.00%").replace("2.41%", "0.00%");
    let dump = DUMP.replace("target=unknown 2560x1440", "target=0x20066c75800 2560x1440");
    let md = md.replace("pixel:8424e87879ebe15c(PS_DeferredTextured)", "pixel:8424e87879ebe15c(PS_DeferredTextured)+mesh:5a2f03dced040456(MS_VS_PedTransformPreSkinD_PositionOnly)");
    let b = Blocker::build(Some(&md), Some(&dump), None, &names(), None);
    assert_eq!(b.first_empty.map(|i| b.chain[i].row.idx), Some(6));
    let why = b.why.reasons.join(" | ");
    assert!(why.contains("draw_mesh_indirect: indirect args 0/204 non-zero, producer cs:c112edc0eb599dcb(avgLuminanceCompute:ComputeLuxCompressionInfo) (bound)"), "{why}");
}

#[test]
fn unbound_top_batches_give_families_and_the_still_pending_ones() {
    let log = "x unbound-top-batch|total=10|distinct=9
x unbound-top|pending|50|9|pixel:7638ef47ca974229,mesh:0eef6c957b18b114
x unbound-top-batch|total=4096|distinct=3
x unbound-top|pending|50|3000|pixel:7638ef47ca974229,mesh:0eef6c957b18b114
x unbound-top|pending|60000|40|pixel:8424e87879ebe15c,mesh:d34877051e6c688d
x unbound-top|refused|900|7|compute:63cac6a56371e315
";
    let u = parse::unbound_in(log);
    assert_eq!(u.len(), 3, "only the last batch counts");
    let fam = families(&u, &names());
    let grass = fam.iter().find(|f| f.name == "PS_DeferredTextured_Foliage").unwrap();
    assert_eq!((grass.pending, grass.live), (3000, 1));
    let old = fam.iter().find(|f| f.name == "PS_DeferredTextured").unwrap();
    assert_eq!((old.pending, old.live), (40, 0), "pending long ago is not still pending");
    let b = Blocker::build(None, None, Some(log), &names(), None);
    assert!(b.note.is_some());
    let text = b.queue_lines().join("\n");
    assert!(text.contains("still pending") && text.contains("PS_DeferredTextured_Foliage"), "{text}");
}

#[test]
fn nothing_to_analyse_says_how_to_get_it() {
    let b = Blocker::build(None, None, None, &HashMap::new(), None);
    assert!(b.lines().join("\n").contains("VICTORY_PASS_TARGETS=1"));
    assert!(b.json().contains("\"first_empty\":null"));
}

#[test]
fn the_chain_takes_the_aspect_of_the_presented_target() {
    let build = |md: &str, dump: Option<&str>, output| Blocker::build(Some(md), dump, None, &names(), output);
    let chain = |md: &str, dump: Option<&str>, output| -> Vec<usize> {
        build(md, dump, output).chain.iter().map(|l| l.row.idx).collect()
    };
    let wide = Some((3440, 1440));
    // A square atlas above the size threshold, beside the 3840x2160 frame.
    let atlas = MD.replace("128x128", "4096x4096");
    assert_eq!(chain(&atlas, Some(DUMP), None), vec![6, 81, 100, 102, 127, 140]);
    // The same frame at 3440x1440: the 16:9 target left over (#140) is off the chain.
    let wide_md = atlas.replace("2560x1440", "3440x1440");
    let wide_dump = DUMP.replace("3840x2160", "3440x1440");
    assert_eq!(chain(&wide_md, Some(&wide_dump), None), vec![6, 81, 100, 102, 127]);
    // No dump names the presented target: 16:9, so the atlas stays off, or what the switch asks for.
    assert_eq!(chain(&atlas, None, None), vec![6, 81, 100, 102, 127, 140]);
    assert_eq!(chain(&wide_md, None, wide), vec![6, 81, 100, 102, 127]);
    // A presented target that is known decides, whatever the switch says.
    assert_eq!(chain(&atlas, Some(DUMP), wide), vec![6, 81, 100, 102, 127, 140]);
    assert!(build(&atlas, None, None).lines()[1].contains("3840x2160"));
    assert_eq!(build(&atlas, Some(DUMP), None).assumed, None);
}
