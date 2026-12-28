//! Image ops per MIMG `dim`: the `OpTypeImage` an access goes through, its
//! coordinate width and operands. Every module is `spirv-val`-clean
//! (`translate_stage` validates).

use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::tests_image_sample::{mimg_dim, translate_stage};

const OP_LOAD: u8 = 0x00;
const OP_STORE: u8 = 0x08;
const OP_RESINFO: u8 = 0x0e;
const OP_SAMPLE: u8 = 0x20;
const OP_SAMPLE_L: u8 = 0x24;

const ONE_D: u8 = 0;
const TWO_D: u8 = 1;
const CUBE: u8 = 3;
const ONE_D_ARRAY: u8 = 4;
const TWO_D_ARRAY: u8 = 5;
const MSAA: u8 = 6;
const MSAA_ARRAY: u8 = 7;

fn insts_of(stage: HwStage, dim: u8, op: u8) -> Vec<(u32, Vec<u32>)> {
    let body = mimg_dim(dim, op, 10, 0, 0xF, false, false);
    let (module, _) = translate_stage(stage, &body);
    parse(&module)
        .expect("valid module")
        .iter()
        .map(|i: &Instruction<'_>| (i.op, i.operands.to_vec()))
        .collect()
}

/// `(dim, arrayed, ms, sampled_kind)` of every `OpTypeImage`.
fn image_types(insts: &[(u32, Vec<u32>)]) -> Vec<(u32, u32, u32, u32)> {
    insts
        .iter()
        .filter(|(op, _)| *op == Op::TypeImage as u32)
        .map(|(_, o)| (o[2], o[4], o[5], o[6]))
        .collect()
}

/// Component count of the vector type of value `id`.
fn width_of(insts: &[(u32, Vec<u32>)], id: u32) -> u32 {
    let ty = insts
        .iter()
        .find(|(op, o)| *op != Op::Variable as u32 && o.get(1) == Some(&id) && o.len() > 2)
        .map(|(_, o)| o[0])
        .expect("value defined");
    insts
        .iter()
        .find(|(op, o)| *op == Op::TypeVector as u32 && o[0] == ty)
        .map_or(1, |(_, o)| o[2])
}

const DIM_1D: u32 = 0;
const DIM_2D: u32 = 1;

#[test]
fn sampled_arrays_and_cubes_declare_arrayed_2d_and_1d() {
    for dim in [TWO_D_ARRAY, CUBE] {
        let i = insts_of(HwStage::Ps, dim, OP_SAMPLE);
        assert!(image_types(&i).contains(&(DIM_2D, 1, 0, 1)), "dim {dim}");
        // No cube type: a cube is a layered 2D image here.
        assert!(!image_types(&i).iter().any(|t| t.0 == 3), "dim {dim}");
        // The exact arm samples a vec3 (s, t, layer); the fallback a vec2.
        let widths: Vec<u32> = i
            .iter()
            .filter(|(op, _)| *op == Op::ImageSampleImplicitLod as u32)
            .map(|(_, o)| width_of(&i, o[3]))
            .collect();
        assert!(widths.contains(&3) && widths.contains(&2), "dim {dim}: {widths:?}");
    }
    let i = insts_of(HwStage::Ps, ONE_D_ARRAY, OP_SAMPLE);
    assert!(image_types(&i).contains(&(DIM_1D, 1, 0, 1)));
    let widths: Vec<u32> = i
        .iter()
        .filter(|(op, _)| *op == Op::ImageSampleImplicitLod as u32)
        .map(|(_, o)| width_of(&i, o[3]))
        .collect();
    assert!(widths.contains(&2), "{widths:?}");
}

#[test]
fn cube_sampling_converts_the_hardware_layer() {
    let cube = insts_of(HwStage::Ps, CUBE, OP_SAMPLE);
    let array = insts_of(HwStage::Ps, TWO_D_ARRAY, OP_SAMPLE);
    let floors = |i: &[(u32, Vec<u32>)]| i.iter().filter(|(op, _)| *op == Op::ExtInst as u32).count();
    assert!(floors(&cube) > floors(&array), "cube must floor z / 8");
}

#[test]
fn explicit_lod_array_sample_validates() {
    let i = insts_of(HwStage::Ps, TWO_D_ARRAY, OP_SAMPLE_L);
    assert!(i.iter().any(|(op, _)| *op == Op::ImageSampleExplicitLod as u32));
}

#[test]
fn loads_fetch_array_and_multisampled_images() {
    for (dim, arrayed, ms, width) in [
        (TWO_D_ARRAY, 1, 0, 3),
        (CUBE, 1, 0, 3),
        (ONE_D_ARRAY, 1, 0, 2),
        (MSAA, 0, 1, 2),
        (MSAA_ARRAY, 1, 1, 3),
    ] {
        let i = insts_of(HwStage::Cs, dim, OP_LOAD);
        let want = if dim == ONE_D_ARRAY { DIM_1D } else { DIM_2D };
        assert!(image_types(&i).contains(&(want, arrayed, ms, 1)), "dim {dim}");
        let fetches: Vec<_> = i
            .iter()
            .filter(|(op, _)| *op == Op::ImageFetch as u32)
            .collect();
        assert!(
            fetches.iter().any(|(_, o)| width_of(&i, o[3]) == width),
            "dim {dim}: coordinate width {width}"
        );
        // A multisampled fetch carries the Sample operand (0x40), not Lod.
        let ms_ops = fetches.iter().filter(|(_, o)| o[4] == 0x40).count();
        assert_eq!(ms_ops > 0, ms == 1, "dim {dim}");
    }
}

#[test]
fn stores_write_arrayed_storage_images_and_multisampled_stays_plain() {
    for (dim, width) in [(TWO_D_ARRAY, 3), (CUBE, 3), (ONE_D_ARRAY, 2)] {
        let i = insts_of(HwStage::Cs, dim, OP_STORE);
        let want = if dim == ONE_D_ARRAY { DIM_1D } else { DIM_2D };
        assert!(image_types(&i).contains(&(want, 1, 0, 2)), "dim {dim}");
        assert!(
            i.iter()
                .filter(|(op, _)| *op == Op::ImageWrite as u32)
                .any(|(_, o)| width_of(&i, o[1]) == width),
            "dim {dim}"
        );
    }
    let i = insts_of(HwStage::Cs, MSAA, OP_STORE);
    assert!(!image_types(&i).iter().any(|t| t.2 == 1 && t.3 == 2));
}

#[test]
fn resinfo_asks_the_right_size() {
    for dim in [TWO_D_ARRAY, CUBE, ONE_D_ARRAY, MSAA, MSAA_ARRAY] {
        let i = insts_of(HwStage::Cs, dim, OP_RESINFO);
        let has = |op: Op| i.iter().any(|(o, _)| *o == op as u32);
        if matches!(dim, MSAA | MSAA_ARRAY) {
            assert!(has(Op::ImageQuerySize), "dim {dim}");
        } else {
            assert!(has(Op::ImageQuerySizeLod), "dim {dim}");
        }
    }
}

#[test]
fn plain_dims_declare_no_extended_alias_and_no_dispatch() {
    // A 2D *sample* declares the 2D-array alias (`with_sample_alias`): see below.
    for (stage, dim, op) in [
        (HwStage::Cs, TWO_D, OP_LOAD),
        (HwStage::Cs, TWO_D, OP_STORE),
        (HwStage::Cs, ONE_D, OP_LOAD),
    ] {
        let i = insts_of(stage, dim, op);
        assert!(
            !image_types(&i).iter().any(|t| t.1 == 1 || t.2 == 1),
            "dim {dim} op {op}"
        );
    }
}

#[test]
fn multisampled_sampling_has_no_form_and_falls_back_to_plain_2d() {
    let i = insts_of(HwStage::Ps, MSAA, OP_SAMPLE);
    assert!(!image_types(&i).iter().any(|t| t.2 == 1));
}

/// A plain 2D sample declares the 2D-array float alias too and dispatches on
/// the descriptor's tag (`image_ext::with_sample_alias`): the hardware samples a
/// 2D-array view through a 2D instruction at its first layer.
#[test]
fn a_plain_2d_sample_declares_the_2d_array_alias() {
    // SAFETY: the emitter only reads it; nextest runs one test per process.
    unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "1") };
    let i = insts_of(HwStage::Ps, TWO_D, OP_SAMPLE);
    assert!(image_types(&i).iter().any(|t| t.1 == 1 && t.2 == 0), "2D-array alias");
}

const OP_LOAD_MIP: u8 = 0x01;

#[test]
fn guarded_samples_merge_the_texel_without_function_storage() {
    for dim in [ONE_D, 2, TWO_D_ARRAY] {
        let i = insts_of(HwStage::Cs, dim, OP_SAMPLE_L);
        let texel = i.iter().find(|(op, _)| *op == Op::ImageSampleExplicitLod as u32).unwrap();
        let vec4 = texel.1[0];
        let ptr = |id| i.iter().any(|(op, o)| {
            *op == Op::TypePointer as u32 && o[0] == id && o[2] == vec4
        });
        assert!(!i.iter().any(|(op, o)| *op == Op::Variable as u32 &&
            o[2] == victory_spirv::enums::StorageClass::Function as u32 && ptr(o[0])));
        // The array branch already proves the descriptor valid. Plain 1D and
        // 3D images still need a zero result when their descriptor is absent.
        assert_eq!(i.iter().any(|(op, o)| *op == Op::Phi as u32 && o[0] == vec4),
            dim != TWO_D_ARRAY, "dim {dim}");
    }
}

/// Basic blocks `(label, body_without_label)` of the entry function.
#[allow(clippy::type_complexity)] fn main_blocks(insts: &[(u32, Vec<u32>)]) -> Vec<(u32, &[(u32, Vec<u32>)])> {
    let entry = insts
        .iter()
        .find(|(op, _)| *op == Op::EntryPoint as u32)
        .map(|(_, o)| o[1])
        .expect("entry point");
    let start = insts
        .iter()
        .position(|(op, o)| *op == Op::Function as u32 && o.get(1) == Some(&entry))
        .expect("entry function");
    let end = start
        + insts[start..]
            .iter()
            .position(|(op, _)| *op == Op::FunctionEnd as u32)
            .expect("function end");
    let func = &insts[start..=end];
    let mut out = Vec::new();
    let mut i = 0;
    while i < func.len() {
        if func[i].0 == Op::Label as u32 {
            let lbl = func[i].1[0];
            let body_start = i + 1;
            let mut body_end = body_start;
            while body_end < func.len()
                && func[body_end].0 != Op::Label as u32
                && func[body_end].0 != Op::FunctionEnd as u32
            {
                body_end += 1;
            }
            out.push((lbl, &func[body_start..body_end]));
            i = body_end;
        } else {
            i += 1;
        }
    }
    out
}

/// Image result IDs produced via `OpImage` from an extended (arrayed or MSAA) `OpTypeImage`.
fn extended_images(insts: &[(u32, Vec<u32>)]) -> std::collections::HashSet<u32> {
    let ext_types: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|(op, o)| *op == Op::TypeImage as u32 && (o[4] == 1 || o[5] == 1))
        .map(|(_, o)| o[0])
        .collect();
    insts
        .iter()
        .filter(|(op, o)| *op == Op::Image as u32 && ext_types.contains(&o[0]))
        .map(|(_, o)| o[1])
        .collect()
}

#[test]
fn exact_extended_loads_skip_redundant_tag_and_bounds_guards() {
    for (dim, op, dmask, a16, d16) in [
        (TWO_D_ARRAY, OP_LOAD, 0xF, false, false),
        (CUBE, OP_LOAD, 0xF, false, false),
        (ONE_D_ARRAY, OP_LOAD, 0xF, false, false),
        (MSAA, OP_LOAD, 0xF, false, false),
        (MSAA_ARRAY, OP_LOAD, 0xF, false, false),
        (TWO_D_ARRAY, OP_LOAD_MIP, 0x7, true, true),
        (TWO_D_ARRAY, OP_LOAD, 0x0, false, false),
    ] {
        let body = mimg_dim(dim, op, 10, 0, dmask, a16, d16);
        let (module, _) = translate_stage(HwStage::Cs, &body);
        let i = parse(&module)
            .expect("valid module")
            .iter()
            .map(|inst: &Instruction<'_>| (inst.op, inst.operands.to_vec()))
            .collect::<Vec<_>>();
        let ext_imgs = extended_images(&i);
        let blocks = main_blocks(&i);
        let ext_fetches: std::collections::HashSet<u32> = blocks
            .iter()
            .filter(|(_, b)| {
                b.iter()
                    .any(|(mop, o)| *mop == Op::ImageFetch as u32 && ext_imgs.contains(&o[2]))
            })
            .map(|(lbl, _)| *lbl)
            .collect();
        assert_eq!(ext_fetches.len(), 2, "dim {dim} op {op} dmask {dmask}");
        let (ext_lbl, ext_body) = blocks
            .iter()
            .find(|(_, b)| {
                b.last().is_some_and(|(mop, o)| {
                    *mop == Op::BranchConditional as u32
                        && ext_fetches.contains(&o[1])
                        && ext_fetches.contains(&o[2])
                })
            })
            .unwrap_or_else(|| panic!("expected direct uint/float split in exact arm for dim {dim}"));
        assert!(
            !ext_body
                .iter()
                .any(|(mop, _)| *mop == Op::IEqual as u32 || *mop == Op::Select as u32),
            "exact arm must not re-check VIEW_TAG or dim tag: dim {dim}"
        );
        assert!(
            blocks.iter().any(|(_, b)| b.last().is_some_and(|(mop, o)| {
                *mop == Op::BranchConditional as u32 && o[1] == *ext_lbl && !ext_fetches.contains(&o[2])
            })),
            "with_image_alias must jump directly to the uint/float split without an outer guard: dim {dim}"
        );
        let is_uint = ext_body.last().unwrap().1[0];
        assert!(blocks.iter().any(|(_, b)| {
            b.last().is_some_and(|(op, o)| *op == Op::BranchConditional as u32 && o[1] == *ext_lbl)
                && b.iter().any(|(op, o)| *op == Op::LogicalAnd as u32 && o[1] == is_uint)
        }), "the uint flag must come from the dispatch block for dim {dim}");
    }
}

#[test]
fn exact_extended_resinfo_skips_guard_and_temp_variables() {
    for dim in [TWO_D_ARRAY, CUBE, ONE_D_ARRAY, MSAA, MSAA_ARRAY] {
        let i = insts_of(HwStage::Cs, dim, OP_RESINFO);
        let ext_imgs = extended_images(&i);
        let blocks = main_blocks(&i);
        let (ext_lbl, ext_body) = blocks
            .iter()
            .find(|(_, b)| {
                b.iter().any(|(mop, o)| {
                    (*mop == Op::ImageQuerySize as u32 || *mop == Op::ImageQuerySizeLod as u32)
                        && ext_imgs.contains(&o[2])
                })
            })
            .unwrap_or_else(|| panic!("expected extended resinfo block for dim {dim}"));
        assert_eq!(
            ext_body.last().map(|(mop, _)| *mop),
            Some(Op::Branch as u32),
            "exact resinfo must not emit an inner guard branch: dim {dim}"
        );
        assert!(
            !ext_body
                .iter()
                .any(|(mop, _)| *mop == Op::IEqual as u32 || *mop == Op::Select as u32),
            "exact resinfo must not re-check VIEW_TAG or dim tag: dim {dim}"
        );
        let (_, dispatch_body) = blocks
            .iter()
            .find(|(_, b)| {
                b.last()
                    .is_some_and(|(mop, o)| *mop == Op::BranchConditional as u32 && o[1] == *ext_lbl)
            })
            .unwrap_or_else(|| panic!("with_image_alias must dispatch directly to exact resinfo: dim {dim}"));
        // All extended aliases, including 1D arrays, fall back to plain 2D.
        // Its null/mismatch guard selects slot zero before querying the image.
        {
            let plain_lbl = dispatch_body.last().expect("terminator").1[2];
            let (_, plain_body) = blocks
                .iter()
                .find(|(lbl, _)| *lbl == plain_lbl)
                .expect("fallback block");
            assert!(plain_body.iter().any(|(op, o)| *op == Op::Select as u32 &&
                plain_body.iter().any(|(use_op, args)| *use_op == Op::AccessChain as u32
                    && args.last() == Some(&o[1]))), "missing fallback slot guard for dim {dim}");
        }
    }
}

#[test]
fn exact_and_fallback_extended_image_loads_preserve_runtime_semantics() {
    use super::ImageDim;
    use super::UINT_IMAGE_BIT;
    use super::memory_guard::VIEW_TAG;
    use super::sim::{self, Val, mem::Hooks};
    use victory_shader::ir::Reg;

    const TABLE: u64 = 0x7100_0000;

    struct FakeImage {
        bytes: std::collections::BTreeMap<u64, u8>,
        coords: Vec<Vec<u32>>,
    }

    impl FakeImage {
        fn new(tag: u32, slot_word: u32) -> Self {
            let words = [tag, 3, 0x55, 0x777, 0x5201_9000, 0x5, slot_word, 0x1234];
            let mut bytes = std::collections::BTreeMap::new();
            for (k, v) in words.iter().enumerate() {
                for b in 0..4 {
                    bytes.insert(TABLE + 4 * k as u64 + b, (v >> (8 * b)) as u8);
                }
            }
            Self {
                bytes,
                coords: Vec::new(),
            }
        }
    }

    impl Hooks for FakeImage {
        fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
            Some(vec![TABLE; 64])
        }
        fn load(&mut self, address: u64, bytes: u32) -> u64 {
            (0..u64::from(bytes)).fold(0, |v, k| {
                v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(0)) << (8 * k)
            })
        }
        fn store(&mut self, _: u64, _: u32, _: u64) {}
        fn lane(&self) -> u32 {
            0
        }
        fn texel_at(&mut self, _op: u32, channel: u32, coord: &[u32]) -> Option<f32> {
            if channel == 0 {
                self.coords.push(coord.to_vec());
            }
            Some(f32::from_bits(0x3f80_0000 + channel + (coord.len() as u32) * 0x100))
        }
        fn image_query(&mut self, op: u32) -> Option<[u32; 3]> {
            Some(if op == 106 { [7; 3] } else { [320, 4, 0] })
        }
    }

    let run = |dim: u8, op: u8, tag: u32, slot_word: u32| -> ([u32; 4], Vec<Vec<u32>>) {
        let body = mimg_dim(dim, op, 10, 0, 0xF, false, false);
        let (module, regs) =
            super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Cs, &body));
        let mut hooks = FakeImage::new(tag, slot_word);
        let out = sim::run_hooked(&module, &[], &mut hooks);
        let mut v = [0u32; 4];
        for (reg, id) in regs {
            if let (Reg::V(k @ 10..=13), Some(Val::Int(val))) = (reg, out.vars.get(&id)) {
                v[(k - 10) as usize] = *val;
            }
        }
        (v, hooks.coords)
    };

    assert_eq!(
        run(TWO_D_ARRAY, OP_LOAD, VIEW_TAG, 4 | ImageDim::TwoDArray.encoded_bits()),
        ([0x3f80_0300, 0x3f80_0301, 0x3f80_0302, 0x3f80_0303], vec![vec![0, 1, 2]])
    );
    assert_eq!(
        run(
            TWO_D_ARRAY,
            OP_LOAD,
            VIEW_TAG,
            4 | UINT_IMAGE_BIT | ImageDim::TwoDArray.encoded_bits()
        ),
        ([0x3f80_0300, 0x3f80_0301, 0x3f80_0302, 0x3f80_0303], vec![vec![0, 1, 2]])
    );
    assert_eq!(
        run(TWO_D_ARRAY, OP_LOAD, VIEW_TAG, 4 | ImageDim::TwoD.encoded_bits()),
        ([0x3f80_0200, 0x3f80_0201, 0x3f80_0202, 0x3f80_0203], vec![vec![0, 1]])
    );
    assert_eq!(
        run(ONE_D_ARRAY, OP_LOAD, VIEW_TAG, 4 | ImageDim::OneDArray.encoded_bits()),
        ([0x3f80_0200, 0x3f80_0201, 0x3f80_0202, 0x3f80_0203], vec![vec![0, 1]])
    );
    // The simulator supplies the same texel even for the 2D stand-in at
    // slot zero. Coordinate width distinguishes it from the exact 2D array.
    let plain = ([0x3f80_0200, 0x3f80_0201, 0x3f80_0202, 0x3f80_0203], vec![vec![0, 1]]);
    assert_eq!(run(ONE_D_ARRAY, OP_LOAD, VIEW_TAG, 4 | ImageDim::TwoD.encoded_bits()), plain);
    assert_eq!(
        run(TWO_D_ARRAY, OP_LOAD, 0x1234_5678, 4 | ImageDim::TwoDArray.encoded_bits()),
        plain
    );
    assert_eq!(run(TWO_D_ARRAY, OP_LOAD, VIEW_TAG, ImageDim::TwoDArray.encoded_bits()), plain);
    assert_eq!(
        run(ONE_D_ARRAY, OP_RESINFO, VIEW_TAG, 4 | ImageDim::OneDArray.encoded_bits()).0,
        [320, 1, 4, 7]
    );
    assert_eq!(
        run(ONE_D_ARRAY, OP_RESINFO, 0x1234_5678, 4 | ImageDim::OneDArray.encoded_bits()).0,
        [320, 4, 1, 7]
    );
}
