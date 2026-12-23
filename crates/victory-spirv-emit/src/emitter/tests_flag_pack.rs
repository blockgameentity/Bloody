//! Unit, `spirv-val`, and `sim` execution tests for `VICTORY_FLAG_PACK` (`emitter/flag_pack.rs`).

use victory_spirv::ops::Op;

use super::flag_pack::{self, Inst, encode_module, parse_module, run};
use super::sim;

const OP_TYPE_VOID: u32 = Op::TypeVoid as u32;
const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FUNCTION: u32 = Op::TypeFunction as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT: u32 = Op::Constant as u32;
const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_BITCAST: u32 = Op::Bitcast as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITFIELD_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_RETURN: u32 = Op::Return as u32;
const SC_FUNCTION: u32 = 7;

fn encode(bound: u32, body: &[Inst]) -> Vec<u8> {
    encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, bound, 0], body, bound)
}

fn i(op: u32, ops: Vec<u32>) -> Inst {
    Inst { op, ops }
}

fn sample_module(extra_var_use: Option<Inst>, extra_store_val: Option<u32>) -> Vec<u8> {
    let mut insts = vec![
        i(Op::Capability as u32, vec![1]),
        i(Op::MemoryModel as u32, vec![0, 1]),
        i(Op::EntryPoint as u32, vec![5, 20, u32::from_le_bytes(*b"main"), 0]),
        i(Op::ExecutionMode as u32, vec![20, 17, 1, 1, 1]),
        i(OP_TYPE_VOID, vec![1]),
        i(OP_TYPE_INT, vec![2, 32, 1]),
        i(OP_TYPE_INT, vec![3, 32, 0]),
        i(OP_TYPE_BOOL, vec![6]),
        i(OP_TYPE_FUNCTION, vec![4, 1]),
        i(OP_TYPE_POINTER, vec![5, SC_FUNCTION, 2]),
        i(OP_CONSTANT, vec![2, 10, 0]),
        i(OP_CONSTANT, vec![2, 11, 1]),
        i(OP_CONSTANT, vec![2, 12, 5]),
        i(OP_CONSTANT, vec![2, 13, (-1i32) as u32]),
        i(OP_FUNCTION, vec![1, 20, 0, 4]),
        i(OP_LABEL, vec![21]),
        i(OP_VARIABLE, vec![5, 30, SC_FUNCTION]),
        i(OP_VARIABLE, vec![5, 31, SC_FUNCTION]),
        i(OP_VARIABLE, vec![5, 32, SC_FUNCTION]),
        i(OP_BRANCH, vec![23]),
        i(OP_LABEL, vec![23]),
        i(OP_STORE, vec![30, 10]),
        i(OP_STORE, vec![31, 10]),
        i(OP_STORE, vec![32, 10]),
        i(OP_BRANCH, vec![22]),
        i(OP_LABEL, vec![22]),
        i(OP_STORE, vec![30, 11]),
        i(OP_STORE, vec![31, extra_store_val.unwrap_or(11)]),
        i(OP_STORE, vec![32, 12]),
        i(OP_LOAD, vec![2, 40, 30]),
        i(OP_LOAD, vec![2, 41, 31]),
        i(OP_LOAD, vec![2, 42, 32]),
    ];
    if let Some(u) = extra_var_use {
        insts.push(u);
    }
    insts.push(i(OP_RETURN, vec![]));
    insts.push(i(OP_FUNCTION_END, vec![]));
    encode(50, &insts)
}

fn validate(spv: &[u8]) {
    let r = crate::validate::validate(spv);
    assert!(r.reason().is_none(), "spirv-val failed: {:?}", r.reason());
}

#[test]
fn packs_coalesces_and_forwards_entry_chain() {
    let spv = sample_module(None, None);
    validate(&spv);
    let (out, stats) = run(&spv).expect("should pack 3 vars into 1 word");
    validate(&out);
    assert_eq!(stats.vars_packed, 3);
    assert_eq!(stats.pack_words, 1);
    assert_eq!(stats.total_bits, 5);
    assert_eq!(stats.dropped_stores, 3); // all 3 zero-inits in single-pred block %23 dropped!
    assert_eq!(stats.forwarded_loads, 3); // all 3 loads in %22 forwarded to constants!
    let (_, parsed) = parse_module(&out).unwrap();
    assert!(!parsed.iter().any(|x| x.op == OP_BITFIELD_UEXTRACT));
    assert!(!parsed.iter().any(|x| x.op == OP_VARIABLE && matches!(x.ops[1], 30..=32)));
    assert_eq!(parsed.iter().filter(|x| x.op == OP_VARIABLE).count(), 1);
    // In %22, the 3 stores coalesce into ONE constant store (%bv = 0b101_1_1)!
    assert_eq!(parsed.iter().filter(|x| x.op == OP_LOAD).count(), 0);
}

#[test]
fn skips_negative_or_escaping_vars() {
    let spv = sample_module(None, Some(13));
    let (out, stats) = run(&spv).expect("should pack remaining 2 vars");
    validate(&out);
    assert_eq!(stats.vars_packed, 2);
    assert_eq!(stats.pack_words, 1);
    let (_, parsed) = parse_module(&out).unwrap();
    assert!(parsed.iter().any(|x| x.op == OP_VARIABLE && x.ops[1] == 31));

    let spv2 = sample_module(Some(i(Op::CopyObject as u32, vec![5, 43, 30])), None);
    let (out2, stats2) = run(&spv2).expect("should pack remaining 2 vars");
    validate(&out2);
    assert_eq!(stats2.vars_packed, 2);
    assert_eq!(stats2.pack_words, 1);
}

#[test]
fn mask_compare_peephole_and_sim_semantics() {
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::{Decoration, StorageClass};
    use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};

    let build_and_run = |branch_taken: u32, expected: [u32; 4]| {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        b.capability(Capability::PhysicalStorageBufferAddresses);
        b.capability(Capability::Int64);
        b.extension("SPV_KHR_physical_storage_buffer");
        b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
        let void = b.void();
        let bool_ = b.bool();
        let i32_ = b.int(32, true);
        let u32_ = b.int(32, false);
        let u64_ = b.int(64, false);
        let arr_u64 = b.runtime_array(u64_);
        b.decorate(arr_u64, Decoration::ArrayStride, &[8]);
        let sb_st = b.struct_of(&[arr_u64]);
        b.decorate(sb_st, Decoration::Block, &[]);
        b.decorate_offset(sb_st, 0, 0);
        let sb_var = b.variable(sb_st, StorageClass::StorageBuffer, None);
        b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
        b.decorate(sb_var, Decoration::Binding, &[0]);

        let main_id = b.id();
        b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
        b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
        let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
        let f0 = b.function_variable(f.entry, i32_, StorageClass::Function, None);
        let f1 = b.function_variable(f.entry, i32_, StorageClass::Function, None);
        let f2 = b.function_variable(f.entry, i32_, StorageClass::Function, None);
        let c0_i = b.constant_i32(0);
        let c1_i = b.constant_i32(1);
        let c5_i = b.constant_i32(5);
        let c7_i = b.constant_i32(7);
        let c0_u = b.constant_u32(0);
        let p_arr = b.pointer(StorageClass::StorageBuffer, arr_u64);
        let p_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
        let arr = b.access_chain(p_arr, sb_var, &[c0_u]);
        let out_base = {
            let p = b.access_chain(p_u64, arr, &[c0_u]);
            b.load(u64_, p)
        };
        let cond_val = {
            let c1_u = b.constant_u32(1);
            let p = b.access_chain(p_u64, arr, &[c1_u]);
            let v = b.load(u64_, p);
            b.uconvert(u32_, v)
        };
        let init_lbl = b.reserve_label().label;
        let then_lbl = b.reserve_label().label;
        let merge_lbl = b.reserve_label().label;
        let use_lbl = b.reserve_label().label;
        let (init_b, then_b, merge_b, use_b) =
            (b.at(init_lbl), b.at(then_lbl), b.at(merge_lbl), b.at(use_lbl));
        b.branch(init_b);
        b.label(init_lbl);
        b.store(f0, c0_i);
        b.store(f1, c0_i);
        b.store(f2, c0_i);
        let take = b.inotequal(bool_, cond_val, c0_u);
        b.selection_merge(merge_b, 0);
        b.branch_conditional(take, then_b, merge_b);
        b.label(then_lbl);
        b.store(f0, c1_i);
        b.store(f1, c5_i);
        b.store(f2, c7_i); // all-ones 3-bit value (pure OR!)
        b.branch(merge_b);
        b.label(merge_lbl);
        b.branch(use_b);
        b.label(use_lbl);
        let l0 = b.load(i32_, f0);
        let l1 = b.load(i32_, f1);
        let l2 = b.load(i32_, f2);
        let l1_raw = b.load(i32_, f1); // second load hits word cache
        let eq_f0 = b.iequal(bool_, l0, c1_i);
        let eq_f1 = b.iequal(bool_, l1, c5_i);
        let ne_f1 = b.inotequal(bool_, l1, c0_i);
        let eq_f2 = b.iequal(bool_, l2, c7_i);
        let r0 = b.select(i32_, eq_f0, c1_i, c0_i);
        let r1 = b.select(i32_, eq_f1, c1_i, c0_i);
        let r2 = b.select(i32_, ne_f1, c1_i, c0_i);
        let r3 = b.select(i32_, eq_f2, l1_raw, c0_i);
        let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);
        for (idx, val) in [r0, r1, r2, r3].into_iter().enumerate() {
            let co = b.constant_u64((idx as u64) * 4);
            let a = b.iadd(u64_, out_base, co);
            let p = b.convert_u_to_ptr(p_out, a);
            b.store_aligned(p, val, 4);
        }
        b.return_void();
        b.end_function(f);
        let base_spv = b.finish();
        validate(&base_spv);
        let (packed_spv, stats) = run(&base_spv).expect("packs 3 vars");
        validate(&packed_spv);
        assert_eq!(stats.vars_packed, 3);
        assert_eq!(stats.pack_words, 1);
        assert_eq!(stats.dropped_stores, 3);
        assert_eq!(stats.coalesced_stores, 2);
        // Builder CSEs `l1` and `l1_raw` to one SSA id used by select + compares, so `l0` and `l2`
        // use MaskCompare (BitwiseAnd) while `l1` shares a single BitFieldUExtract across all 3 uses.
        assert_eq!(stats.mask_cmp_loads, 2);

        // Verify exact sim parity!
        struct Mem {
            storage: Vec<u64>,
            out: [u32; 4],
        }
        impl sim::mem::Hooks for Mem {
            fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
                Some(self.storage.clone())
            }
            fn load(&mut self, _a: u64, _b: u32) -> u64 {
                0
            }
            fn store(&mut self, a: u64, _b: u32, v: u64) {
                self.out[((a - 0x2000_0000) / 4) as usize] = v as u32;
            }
            fn lane(&self) -> u32 {
                0
            }
        }
        let mut m1 = Mem { storage: vec![0x2000_0000, u64::from(branch_taken)], out: [0; 4] };
        let mut m2 = Mem { storage: vec![0x2000_0000, u64::from(branch_taken)], out: [0; 4] };
        sim::run_hooked(&base_spv, &[], &mut m1);
        sim::run_hooked(&packed_spv, &[], &mut m2);
        assert_eq!(m1.out, expected);
        assert_eq!(m2.out, expected);

        // Ensure zero BitFieldUExtract for mask-compare loads and only 1 load of the pack word!
        let (_, parsed) = parse_module(&packed_spv).unwrap();
        assert_eq!(parsed.iter().filter(|x| x.op == OP_BITFIELD_UEXTRACT).count(), 1);
        assert_eq!(parsed.iter().filter(|x| x.op == OP_BITWISE_AND).count(), 2);
        let _ = (OP_BITWISE_OR, OP_BITCAST, OP_IEQUAL, OP_INOT_EQUAL);
    };

    build_and_run(0, [0, 0, 0, 0]);
    build_and_run(1, [1, 1, 1, 5]);
}

#[test]
#[ignore]
fn sample_flag_pack_dump() {
    for name in ["19f092b5c239b260", "0c9f3d9ebbfdbfb6", "b2c93c42aec7b260", "e93df6716fe499af"] {
        let path = format!("/tmp/{name}.spv");
        let Ok(spv) = std::fs::read(&path) else { continue };
        match run(&spv) {
            Some((out, stats)) => {
                let (_, base_i) = parse_module(&spv).unwrap();
                let (_, pack_i) = parse_module(&out).unwrap();
                validate(&out);
                println!(
                    "{name} flag_pack: {stats:?} | insts {} -> {} ({:+}) | spirv-val OK",
                    base_i.len(),
                    pack_i.len(),
                    pack_i.len() as isize - base_i.len() as isize
                );
                std::fs::write(format!("/tmp/{name}.packed2.spv"), &out).unwrap();
            }
            None => println!("{name} flag_pack: no change"),
        }
    }
    let _ = flag_pack::enabled();
}

#[test]
fn decorated_locals_and_loads_stay_unpacked() {
    let (header, mut insts) = parse_module(&sample_module(None, None)).unwrap();
    // Excluding two of the three flags leaves no pair to pack.
    for id in [30, 41] {
        insts.insert(4, i(Op::Decorate as u32, vec![id, 0])); // RelaxedPrecision
    }
    let bytes = encode(header[3], &insts);
    validate(&bytes);
    assert!(run(&bytes).is_none());
}
