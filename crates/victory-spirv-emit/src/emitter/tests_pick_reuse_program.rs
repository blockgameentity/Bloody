//! The pass on whole translations, and over a folder of finished modules (the census of the title's programs).

use victory_shader::native::{HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::super::super::tests_image_sample::mimg_dim;
use super::*;

/// A pixel program: a view from the table (`s0`), then for each entry the S# at that byte of the sampler heap (`s2`) and a
/// sample through it. Register pairs `s4`, `s6` are the two addresses.
fn native(sharps: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, 0xBE85_0380, // s_mov_b32 s4, s0; s5, 0
        0xBE86_0302, 0xBE87_0380, // s_mov_b32 s6, s2; s7, 0
        0xF40C_0202, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
    ];
    words.extend((0..6u32).map(|k| 0x7E00_0280 + (k << 17) + k)); // v_mov_b32 v<k>, <k>
    for (k, &at) in sharps.iter().enumerate() {
        // A repeated entry samples through the S# already loaded. (Read again, it is behind a branch of its own here: no
        // module-wide zero page in so small a program, so two reads are two values.)
        if k == 0 || sharps[k - 1] != at {
            words.extend([0xF408_0403, 0xFA00_0000 | at, 0xBF8C_C07F]); // s_load_dwordx4 s[16:19], s[6:7], at
        }
        words.extend(mimg_dim(1, 0x27, 10 + 4 * k as u8, 0, 0xF, false, false)); // image_sample_lz
        // exp mrt<k> v<vdata..+3>
        let v = 10 + 4 * k as u32;
        let last = if k + 1 == sharps.len() { 0x1800 } else { 0 };
        words.extend([0xF800_000F | last | (k as u32) << 4, v | (v + 1) << 8 | (v + 2) << 16 | (v + 3) << 24]);
    }
    words.push(0xBF81_0000);
    let param = |root, user_data| RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot: 0 };
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::SamplerHeap, 2)],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The module of `sharps` with the switch at `value`, and its hashes.
fn translated(sharps: &[u32], value: Option<&str>) -> (Vec<u8>, usize) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe {
        match value {
            Some(v) => std::env::set_var("VICTORY_SAMPLER_PICK_REUSE", v),
            None => std::env::remove_var("VICTORY_SAMPLER_PICK_REUSE"),
        }
    }
    let spirv = crate::driver::translate_program(&native(sharps)).expect("shader translates").spirv;
    assert_eq!(validate(&spirv), None);
    let n = picks_of(&spirv);
    (spirv, n)
}

/// The hashes of any module.
fn picks_of(m: &[u8]) -> usize {
    let (w, insts) = to_words(m).expect("it parses");
    let last: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == Op::Constant as u32)
        .map(|&i| ops_of(&w, i))
        .filter(|o| o.len() == 3 && o[2] == LAST_MULTIPLIER)
        .map(|o| o[1])
        .collect();
    insts.iter().filter(|&&i| i.op == OP_IMUL && ops_of(&w, i)[2..].iter().any(|a| last.contains(a))).count()
}

#[test]
fn a_program_that_samples_through_one_sampler_hashes_it_once() {
    let (plain, before) = translated(&[0x400, 0x400, 0x400], None);
    assert_eq!(translated(&[0x400, 0x400, 0x400], Some("0")).0, plain, "off is the old module");
    let (shared, after) = translated(&[0x400, 0x400, 0x400], Some("1"));
    assert!(before > 1, "{before} hashes without the pass");
    assert_eq!(after, 1);
    assert!(shared.len() < plain.len());
}

#[test]
fn a_program_with_two_samplers_keeps_two_hashes() {
    let (_, before) = translated(&[0x400, 0x400, 0x410], None);
    let (_, after) = translated(&[0x400, 0x400, 0x410], Some("1"));
    assert!(before > 2, "{before} hashes without the pass");
    assert_eq!(after, 2);
}

/// `PICK_CENSUS=<folder of .spv>`: runs the pass over each, writes `<name>.new` beside it, checks it with `spirv-val` and
/// prints hashes and bytes before and after. The native programs are not at hand, so none counts as asking for fresh memory.
#[test]
#[ignore = "needs a folder of the title's modules"]
fn census() {
    let folder = std::path::PathBuf::from(std::env::var_os("PICK_CENSUS").expect("PICK_CENSUS names a folder"));
    let files: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "spv"))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let old = std::fs::read(path).unwrap();
                    let start = std::time::Instant::now();
                    let new = run(&old, false);
                    let ms = start.elapsed().as_millis();
                    let name = path.file_stem().unwrap().to_string_lossy();
                    let Some(new) = new else {
                        println!("census\t{name}\t{0}\t{0}\t{1}\t{1}\t{ms}", picks_of(&old), old.len());
                        continue;
                    };
                    assert_eq!(validate(&new), None, "{name}");
                    println!("census\t{name}\t{}\t{}\t{}\t{}\t{ms}", picks_of(&old), picks_of(&new), old.len(), new.len());
                    std::fs::write(path.with_extension("new"), new).unwrap();
                }
            });
        }
    });
}
