//! The patches for 3440x1440, decoded from the bytes we generate, and all of them put into a made-up
//! image. The stock bytes here are ours, of the same shape as the title's: none of them is the title's.

use super::plan::{CODE, FIXED, Plan, build, data};
use super::sites::{self, *};
use super::size::{Output, asked};
use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic};

const WIDE: Output = Output {
    width: 3440,
    height: 1440,
};
/// The image offset our block would have behind the title.
const BLOCK: usize = 0xb07_0000;
const IMAGE: usize = 0xb06_d000;

/// Bytes of our own for a site: an instruction with a displacement where the plan changes one.
fn stock(site: Site) -> Vec<u8> {
    if site == PRESETS {
        return [
            (1280u32, 720u32),
            (1600, 900),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
        ]
        .iter()
        .flat_map(|&(w, h)| [w, h, 60, 1])
        .flat_map(u32::to_le_bytes)
        .collect();
    }
    if site == ASPECTS {
        return [1.7f32, 1.6, 1.3, 2.3, 1.9, 1.25, 1.5, 1.65]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
    }
    let loads = UI_WIDTH_LOADS
        .iter()
        .chain(&UI_HEIGHT_LOADS)
        .chain(&PAGE_ARRAY)
        .chain(&ASPECT_CALL);
    let changed = [
        SCREEN_RECT,
        UI_PIXEL_W,
        UI_PIXEL_H,
        FOV_BASE,
        CANVAS_FIT,
        MOVIE_DRAW,
    ];
    if site == MOVIE_COLOUR {
        return vec![0x81, 0xcd, 0x56, 0x34, 0x12, 0]; // or ebp, 123456h
    }
    if site == BARS_TOP {
        return vec![0xc4, 0xe2, 0x79, 0x18, 0x15, 0, 0, 0, 0]; // vbroadcastss xmm2, [..]
    }
    if !loads.chain(&changed).any(|s| *s == site) {
        return vec![0x90; site.len];
    }
    let (opcode, tail): (&[u8], &[u8]) = match site.len {
        5 => (&[0xe8], &[]),                             // call
        6 => (&[0x8b, 0x05], &[]),                       // mov eax, [..]
        7 => (&[0x48, 0x8d, 0x05], &[]),                 // lea rax, [..]
        8 => (&[0xc5, 0xfa, 0x10, 0x05], &[]),           // vmovss xmm0, [..]
        _ => (&[0xc4, 0xe3, 0x79, 0x22, 0x05], &[0x01]), // vpinsrd xmm0, xmm0, [..], 1
    };
    [opcode, &[0; 4], tail].concat()
}

fn plan(output: Output) -> Plan<'static> {
    build(output, BLOCK, &stock)
}

fn decode(bytes: &[u8], at: usize) -> Vec<Instruction> {
    Decoder::with_ip(64, bytes, at as u64, DecoderOptions::NONE)
        .into_iter()
        .collect()
}

/// The one instruction (or more) an edit leaves at a site.
fn edited(p: &Plan, site: Site) -> Vec<Instruction> {
    let edit = p
        .edits
        .iter()
        .find(|e| e.at == site.at)
        .expect("the site is edited");
    assert_eq!(edit.bytes.len(), site.len);
    decode(&edit.bytes, site.at)
}

fn bytes(p: &Plan, site: Site) -> Vec<u8> {
    p.edits
        .iter()
        .find(|e| e.at == site.at)
        .expect("the site is edited")
        .bytes
        .clone()
}

/// Our routine a site jumps or calls into, up to its padding.
fn routine(p: &Plan, site: Site) -> Vec<Instruction> {
    let start = edited(p, site)[0].near_branch_target() as usize;
    let code = p.asm.code();
    assert!(
        (BLOCK..BLOCK + code.len()).contains(&start),
        "+{:#x} leads to our code",
        site.at
    );
    decode(&code[start - BLOCK..], start)
        .into_iter()
        .take_while(|i| i.mnemonic() != Mnemonic::Int3)
        .collect()
}

fn has_imm(code: &[Instruction], value: u32) -> bool {
    code.iter()
        .any(|i| (0..i.op_count()).any(|op| i.try_immediate(op).is_ok_and(|v| v as u32 == value)))
}

fn f32s(p: &Plan, at: usize, n: usize) -> Vec<f32> {
    let from = at - CODE;
    p.data()[from..from + 4 * n]
        .as_chunks::<4>().0.iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn calls(code: &[Instruction]) -> Vec<u64> {
    code.iter()
        .filter(|i| i.mnemonic() == Mnemonic::Call)
        .map(Instruction::near_branch_target)
        .collect()
}

#[test]
fn sizes_and_refusals() {
    let ask = |vars: &'static [(&str, &str)], x| {
        asked(
            |n| vars.iter().find(|v| v.0 == n).map(|v| v.1.to_owned()),
            x,
        )
    };
    assert_eq!(ask(&[], true), Ok(None));
    assert_eq!(ask(&[("VICTORY_NATIVE_1440P", "1")], false), Ok(None));
    for off in ["", " ", "0", "off", "OFF", "Off"] {
        let var = |n: &str| (n == "VICTORY_OUTPUT").then(|| off.to_owned());
        assert_eq!(asked(var, true), Ok(None), "{off:?}");
    }
    assert_eq!(
        ask(&[("VICTORY_OUTPUT", " 3440x1440 ")], true),
        Ok(Some(WIDE))
    );
    assert!(
        ask(&[("VICTORY_OUTPUT", "3440x1440")], false).is_err(),
        "Series S"
    );
    assert!(
        ask(
            &[
                ("VICTORY_OUTPUT", "3440x1440"),
                ("VICTORY_NATIVE_1440P", "1")
            ],
            true
        )
        .is_err()
    );
    assert!(
        ask(
            &[
                ("VICTORY_OUTPUT", "3440x1440"),
                ("VICTORY_RENDER_1080P", "1")
            ],
            true
        )
        .is_err()
    );
    assert!(
        ask(
            &[
                ("VICTORY_OUTPUT", "3440x1440"),
                ("VICTORY_RENDER_1080P", "0")
            ],
            true
        )
        .is_ok()
    );
    for bad in [
        "",
        "wide",
        "3440",
        "3440x",
        "3441x1440",
        "320x200",
        "5120x1440",
        "3840x1080",
        "3840x2160",
        "1440x3440",
        "2560x600",
    ] {
        assert!(Output::parse(bad).is_err(), "{bad}");
        let var = |n: &str| (n == "VICTORY_OUTPUT").then(|| bad.to_owned());
        assert_eq!(asked(var, true).is_err(), !bad.is_empty(), "{bad}");
    }
    // Every size taken here is one the window and the reports read the same way.
    for spec in ["3440x1440", " 2560 X 1080 "] {
        let output = Output::parse(spec).expect(spec);
        assert_eq!(
            victory_core::output::parse_size(spec),
            Some((output.width, output.height))
        );
    }
    for good in [
        "640x360",
        "2560x1080",
        "2560x1440",
        "3440x1440",
        "3840x1600",
    ] {
        let output = Output::parse(good).expect(good);
        assert!(output.ui_scale() > 1.0, "{good}");
        assert!(plan(output).asm.code().len() <= CODE);
    }
    assert_eq!(WIDE.ui_size(), (5160, 2160));
    assert_eq!(WIDE.target_heap(), 2955 << 20);
    assert_eq!(WIDE.target_pages(), Some(15265));
    let small = Output {
        width: 2560,
        height: 1080,
    };
    assert_eq!(
        (small.target_heap(), small.target_pages()),
        (2199 << 20, None),
        "stock pools"
    );
}

#[test]
fn every_site_is_edited_once_and_none_overlap() {
    let mut ranges: Vec<(usize, usize)> =
        sites::all().iter().map(|s| (s.at, s.at + s.len)).collect();
    ranges.sort_unstable();
    assert_eq!(ranges.len(), 124);
    assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0));
    assert!(sites::all().iter().all(|s| s.hash.len() == 32));
    let p = plan(WIDE);
    let mut edits: Vec<(usize, usize)> = p
        .edits
        .iter()
        .map(|e| (e.at, e.at + e.bytes.len()))
        .collect();
    edits.sort_unstable();
    assert_eq!(edits, ranges);
}

/// Every instruction decodes, every branch lands on one of ours or on the place in the title it is
/// meant for, and every address we form is our data's.
#[test]
fn our_code_leads_nowhere_else() {
    let p = plan(WIDE);
    let code = decode(p.asm.code(), BLOCK);
    let starts: Vec<u64> = code.iter().map(Instruction::ip).collect();
    let mut outside: Vec<u64> = sites::all().iter().map(|s| (s.at + s.len) as u64).collect();
    outside.extend([0x4fa_3249, 0x4fa_322c, 0x7b_cd50, 0x5_1b60, 0x3a1_ae00]);
    for i in &code {
        assert!(!i.is_invalid(), "{:#x}", i.ip());
        let near = i.near_branch_target();
        if near != 0 {
            assert!(
                starts.contains(&near) || outside.contains(&near),
                "{:#x} -> {near:#x}",
                i.ip()
            );
        }
        if i.is_ip_rel_memory_operand() {
            let to = i.ip_rel_memory_address();
            let ours = (BLOCK + CODE) as u64..(BLOCK + data::END) as u64;
            assert!(
                ours.contains(&to) || [0x13c_bb37, 0x404_21b0].contains(&to),
                "{:#x} reads {to:#x}",
                i.ip()
            );
        }
    }
}

#[test]
fn resolution_group() {
    let p = plan(WIDE);
    let words: Vec<u32> = bytes(&p, PRESETS)
        .as_chunks::<4>().0.iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(
        words[12..],
        [2560, 1440, 60, 1, 3440, 1440, 60, 1],
        "only 4K is larger"
    );
    let code = edited(&p, OUTPUT_SIZE);
    assert!(has_imm(&code[..1], 3440) && has_imm(&code[2..3], 1440));
    assert_eq!(calls(&code), [0x247_8130, 0xd8_c3a0]);
    assert_eq!(code[4].ip_rel_memory_address(), 0xa94_38d0);
    let end = (OUTPUT_SIZE.at + OUTPUT_SIZE.len) as u64;
    for jump in code
        .iter()
        .filter(|i| matches!(i.mnemonic(), Mnemonic::Je | Mnemonic::Jmp))
    {
        assert_eq!(jump.near_branch_target(), end);
    }
    assert_eq!(
        bytes(&p, FALLBACK_SIZE),
        [3440f32.to_le_bytes(), 1440f32.to_le_bytes()].concat()
    );
    assert_eq!(
        edited(&p, SCREEN_RECT)[0].ip_rel_memory_address(),
        0xa94_38cc
    );
    for (site, at) in [
        (UI_PIXEL_W, data::AUTHORED),
        (UI_PIXEL_H, data::AUTHORED + 4),
    ] {
        assert_eq!(
            edited(&p, site)[0].ip_rel_memory_address(),
            (BLOCK + at) as u64
        );
    }
    let authored = &p.data()[data::AUTHORED - CODE..][..8];
    assert_eq!(
        authored,
        [3840u32.to_le_bytes(), 2160u32.to_le_bytes()].concat()
    );
    let scale = edited(&p, SCENE_SCALE);
    assert_eq!((scale.len(), scale[0].memory_displacement64()), (1, 0x90));
    assert!(
        has_imm(&scale, 1f32.to_bits()),
        "the scene is as large as the output"
    );
    assert_eq!(bytes(&p, TARGET_HEAP), (2955u64 << 20).to_le_bytes());
    let pool = edited(&p, PAGE_POOL);
    assert!(has_imm(&pool, 15265) && has_imm(&pool, 16));
    assert_eq!(calls(&pool), [0x5eb_2780]);
    for site in PAGE_ARRAY {
        assert_eq!(
            edited(&p, site)[0].ip_rel_memory_address(),
            (BLOCK + FIXED) as u64
        );
    }
    for site in [POOL_ASSERT, UI_WINDOW] {
        assert_eq!(edited(&p, site)[0].mnemonic(), Mnemonic::Jmp);
    }
}

/// The title calls its aspect getter in 15 places (`victory inspect --xrefs 0x73c0d0`).
#[test]
fn every_caller_of_the_aspect_getter_is_decided_once() {
    let mut callers: Vec<usize> = ASPECT_CALL
        .iter()
        .map(|s| s.at)
        .chain(ASPECT_KEPT)
        .collect();
    callers.sort_unstable();
    callers.dedup();
    assert_eq!(callers.len(), 15);
    assert!(ASPECT_CALL.iter().all(|s| s.len == 5), "a near call");
}

#[test]
fn camera_group() {
    let p = plan(WIDE);
    let aspect = 3440f32 / 1440.0;
    assert_eq!(f32s(&p, data::ASPECT, 1), [aspect]);
    assert_eq!(
        bytes(&p, ASPECTS)[20..24],
        aspect.to_le_bytes(),
        "5:4 gives way"
    );
    for call in ASPECT_CALL {
        let getter = routine(&p, call);
        assert_eq!(edited(&p, call)[0].mnemonic(), Mnemonic::Call);
        assert_eq!(getter[0].mnemonic(), Mnemonic::Vmovss);
        assert_eq!(getter[0].op0_register(), iced_x86::Register::XMM0);
        assert_eq!(
            getter[0].ip_rel_memory_address(),
            (BLOCK + data::ASPECT) as u64
        );
        assert_eq!((getter.len(), getter[1].mnemonic()), (2, Mnemonic::Ret));
    }
    assert_eq!(
        edited(&p, FOV_BASE)[0].ip_rel_memory_address(),
        (BLOCK + data::ASPECT) as u64
    );
    assert!(
        edited(&p, FOV_SNAP)
            .iter()
            .all(|i| i.mnemonic() == Mnemonic::Nop)
    );
}

#[test]
fn ui_group() {
    let p = plan(WIDE);
    let projection = routine(&p, PROJECTION);
    for v in [2.0 / 3840.0, -2.0 / 2160.0, 2.0 / 3440.0, -2.0 / 1440.0f64] {
        assert!(has_imm(&projection, (v as f32).to_bits()), "{v}");
    }
    let last = projection.last().expect("code");
    assert_eq!(last.near_branch_target(), 0x4fa_322c);
    assert_eq!(
        routine(&p, CANVAS_FIT)
            .last()
            .expect("code")
            .near_branch_target(),
        0x7b_cd50
    );
    let menu = routine(&p, SET_VIEWPORT);
    for v in [3440, 1440, 5160, 2160, 1.5f32.to_bits()] {
        assert!(has_imm(&menu, v), "{v}");
    }
    for site in [VIEW_UPDATE, SCALE_MODE, SET_VIEWPORT] {
        let code = routine(&p, site);
        assert_eq!(
            code.last().expect("code").near_branch_target(),
            (site.at + site.len) as u64
        );
        // The title's own instructions (here `nop`s) run right before the way back, or first.
        assert_eq!(
            code.iter()
                .filter(|i| i.mnemonic() == Mnemonic::Nop)
                .count(),
            site.len
        );
    }
}

#[test]
fn hud_group() {
    let p = plan(WIDE);
    let size = &p.data()[data::UI_SIZE - CODE..][..8];
    assert_eq!(
        size,
        [5160u32.to_le_bytes(), 2160u32.to_le_bytes()].concat()
    );
    for (loads, at) in [
        (UI_WIDTH_LOADS, data::UI_SIZE),
        (UI_HEIGHT_LOADS, data::UI_SIZE + 4),
    ] {
        for load in loads {
            let code = edited(&p, load);
            assert_eq!(code.len(), 1);
            assert_eq!(
                code[0].ip_rel_memory_address(),
                (BLOCK + at) as u64,
                "+{:#x}",
                load.at
            );
        }
    }
    for site in [DEPTH_GET, DEPTH_MAKE] {
        assert!(
            edited(&p, site)
                .iter()
                .all(|i| i.mnemonic() == Mnemonic::Nop)
        );
    }
    let update = routine(&p, MOVIE_UPDATE);
    let pairs: Vec<u64> = update
        .iter()
        .filter(|i| i.mnemonic() == Mnemonic::Mov && i.op1_kind() == iced_x86::OpKind::Immediate64)
        .map(Instruction::immediate64)
        .collect();
    let screen = u64::from(3440f32.to_bits()) | u64::from(1440f32.to_bits()) << 32;
    assert_eq!(pairs, [screen, 5160 | 2160 << 32]);
}

#[test]
fn map_group() {
    let p = plan(WIDE);
    assert_eq!(f32s(&p, data::STAGE_OFFSET, 4), [660.0, 0.0, 0.0, 0.0]);
    assert_eq!(f32s(&p, data::STAGE_SCALE, 4), [1.0; 4]);
    let third = (2.0f64 / 3.0) as f32;
    assert_eq!(f32s(&p, data::UI_TO_SCREEN, 4), [third, third, 1.0, 1.0]);
    assert_eq!(f32s(&p, data::STAGE_UNSCALE, 1), [1.0]);
    for (i, site) in CURSOR_READ.into_iter().enumerate() {
        let read: Vec<Mnemonic> = routine(&p, site)
            .iter()
            .map(Instruction::mnemonic)
            .filter(|m| !matches!(m, Mnemonic::Nop | Mnemonic::Jmp))
            .collect();
        let whole = [Mnemonic::Vmulps, Mnemonic::Vaddps, Mnemonic::Vmulps];
        assert_eq!(read, whole[..if i == 4 { 2 } else { 3 }], "+{:#x}", site.at);
    }
    let fields: Vec<Vec<u8>> = CAM_SIZE
        .iter()
        .map(|s| bytes(&p, *s)[s.len - 4..].to_vec())
        .collect();
    let field = |v: u32| v.to_le_bytes().to_vec();
    assert_eq!(
        fields,
        [0x1ac00, 0x1ac00, 0x1ac00, 0x1ac04, 0x1ac00].map(field)
    );
    // The window's setup is called, not jumped to, and our frame is undone.
    let window = routine(&p, MAP_WINDOW);
    assert_eq!(calls(&window).len(), 1);
    assert!(window.iter().any(|i| i.mnemonic() == Mnemonic::Ret));
}

#[cfg(any(windows, target_os = "linux"))]
mod cinema;
#[cfg(any(windows, target_os = "linux"))]
mod in_memory {
    use super::super::install;
    use super::*;

    /// An image as large as the title's with our stock bytes at every site, and their hashes.
    fn image() -> (memmap2::MmapMut, Vec<Site>) {
        let mut image = memmap2::MmapMut::map_anon(IMAGE).expect("memory");
        let checked = sites::all()
            .into_iter()
            .map(|site| {
                let bytes = stock(site);
                image[site.at..site.at + site.len].copy_from_slice(&bytes);
                Site {
                    hash: victory_core::hash::hash(&bytes).to_hex().leak(),
                    ..site
                }
            })
            .collect();
        (image, checked)
    }

    #[test]
    fn all_groups_go_into_an_image_and_the_aspect_getter_runs() {
        let (image, checked) = image();
        let base = image.as_ptr() as usize;
        // SAFETY: our own memory; none of it runs but the getter below.
        let done = unsafe { install(base, IMAGE, WIDE, &checked) }.expect("patched");
        assert_eq!(done.sites, 124);
        assert!(done.block >= base + IMAGE);
        let p = build(WIDE, done.block - base, &stock);
        for edit in &p.edits {
            assert_eq!(
                image[edit.at..edit.at + edit.bytes.len()],
                edit.bytes,
                "+{:#x}",
                edit.at
            );
        }
        let call = decode(&image[ASPECT_CALL[0].at..][..5], ASPECT_CALL[0].at)[0];
        // SAFETY: `vmovss xmm0, [rip+..] ; ret` in our block, on a machine that runs the title (AVX).
        if std::arch::is_x86_feature_detected!("avx") {
            let getter: extern "win64" fn() -> f32 =
                unsafe { std::mem::transmute(base + call.near_branch_target() as usize) };
            assert_eq!(getter(), 3440f32 / 1440.0);
        }
        // SAFETY: the last entry of the page array, which the title will write.
        unsafe {
            ((done.block + FIXED) as *mut u64)
                .add(15264)
                .write_volatile(1)
        };
    }

    #[test]
    fn one_other_byte_refuses_everything() {
        let (mut image, checked) = image();
        image[CURSOR_X.at] ^= 1;
        let base = image.as_ptr() as usize;
        // SAFETY: our own memory, and nothing runs it.
        let why = unsafe { install(base, IMAGE, WIDE, &checked) }.expect_err("refused");
        assert!(
            why.contains("1 of 124") && why.contains("+0x2324701"),
            "{why}"
        );
        // Not `checked`: its hashes are ours, and `stock` knows a site by its whole value.
        for site in sites::all().into_iter().filter(|s| s.at != CURSOR_X.at) {
            assert_eq!(
                image[site.at..site.at + site.len],
                stock(site),
                "+{:#x}",
                site.at
            );
        }
        // SAFETY: as above; another build's image can also be shorter.
        assert!(unsafe { install(base, 0x1000, WIDE, &checked) }.is_err());
    }
}
