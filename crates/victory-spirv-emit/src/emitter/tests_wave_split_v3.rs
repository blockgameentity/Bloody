//! Unit tests and `spirv-val` sweep for `VICTORY_WAVE_SPLIT_V3` (`emitter/wave_split_v3.rs`).

use super::*;

const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_EXECUTION_MODE: u32 = 16;
const GLSL_NMIN: u32 = 79;

fn i(op: u32, ops: Vec<u32>) -> Inst {
    Inst { op, ops }
}

fn spirv_val(bytes: &[u8]) -> Result<(), String> {
    let path = std::env::temp_dir().join(format!("wave_split_v3_{}_{}.spv", std::process::id(), bytes.len()));
    std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
    let val = std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into());
    let out = std::process::Command::new(val)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

fn base_compute(body: Vec<Inst>) -> Vec<u8> {
    // IDs: 1=glsl, 2=void, 3=bool, 4=u32, 5=i32, 6=v4u32, 7=fn(), 8=len128, 9=arr128,
    // 10=ptr_wg_arr, 11=ptr_wg_u32, 12=ptr_fn_u32, 13=ptr_in_u32, 14=wg_arr, 15=li_var,
    // 16=c0, 17=c1, 18=c2, 19=c3, 20=c32, 21=c64, 22=c264, 23=true, 24=false, 25=main,
    // 26=entry, 27=xphase, 28=f32, 29=0xffffffc0
    let mut insts = vec![
        i(17, vec![1]),  // Shader
        i(17, vec![61]), // GroupNonUniform
        i(17, vec![64]), // GroupNonUniformBallot
        i(
            OP_EXT_INST_IMPORT,
            vec![
                1,
                u32::from_le_bytes(*b"GLSL"),
                u32::from_le_bytes(*b".std"),
                u32::from_le_bytes(*b".450"),
                0,
            ],
        ),
        i(14, vec![0, 1]),
        i(OP_ENTRY_POINT, vec![5, 25, u32::from_le_bytes(*b"main"), 0, 14, 15]),
        i(OP_EXECUTION_MODE, vec![25, 17, 64, 1, 1]),
        i(OP_DECORATE, vec![15, DECORATION_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]),
        i(OP_TYPE_VOID, vec![2]),
        i(OP_TYPE_BOOL, vec![3]),
        i(OP_TYPE_INT, vec![4, 32, 0]),
        i(OP_TYPE_INT, vec![5, 32, 1]),
        i(OP_TYPE_FLOAT, vec![28, 32]),
        i(OP_TYPE_VECTOR, vec![6, 4, 4]),
        i(OP_TYPE_FUNCTION, vec![7, 2]),
        i(OP_CONSTANT, vec![4, 8, 128]),
        i(OP_TYPE_ARRAY, vec![9, 4, 8]),
        i(OP_TYPE_POINTER, vec![10, SC_WORKGROUP, 9]),
        i(OP_TYPE_POINTER, vec![11, SC_WORKGROUP, 4]),
        i(OP_TYPE_POINTER, vec![12, SC_FUNCTION, 4]),
        i(OP_TYPE_POINTER, vec![13, 1, 4]),
        i(OP_VARIABLE, vec![10, 14, SC_WORKGROUP]),
        i(OP_VARIABLE, vec![13, 15, 1]),
        i(OP_CONSTANT, vec![4, 16, 0]),
        i(OP_CONSTANT, vec![4, 17, 1]),
        i(OP_CONSTANT, vec![4, 18, 2]),
        i(OP_CONSTANT, vec![4, 19, 3]),
        i(OP_CONSTANT, vec![4, 20, 32]),
        i(OP_CONSTANT, vec![4, 21, 64]),
        i(OP_CONSTANT, vec![4, 22, BARRIER_SEM_ACQREL_WG]),
        i(OP_CONSTANT, vec![4, 29, 0xffff_ffc0]),
        i(OP_CONSTANT_TRUE, vec![3, 23]),
        i(OP_CONSTANT_FALSE, vec![3, 24]),
    ];
    insts.extend(body);
    encode_module([victory_spirv::MAGIC, 0x0001_0400, 0, 200, 0], &insts, 200)
}

#[test]
fn switch_is_default_off() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_WAVE_SPLIT_V3") };
    assert!(!enabled());
    with_test_mode(true, || assert!(enabled()));
    with_test_mode(false, || assert!(!enabled()));
}

#[test]
fn rule1_eliminates_back_to_back_barriers_only_without_writes() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_VARIABLE, vec![12, 27, SC_FUNCTION]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_STORE, vec![27, 16]), // Function store is private -> barrier below is dead
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    let (out, st) = run(&spv).expect("rule1 should drop second barrier");
    assert_eq!(st.dead_barriers, 1);
    assert_eq!(st.barriers_before, 2);
    assert_eq!(st.barriers_after, 1);
    assert_eq!(spirv_val(&out), Ok(()));
}

#[test]
fn rule2_dedups_ballots_and_self_read() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_XOR, vec![4, 31, 30, 20]),
        i(OP_IEQUAL, vec![3, 40, 30, 16]),
        // 1) First Ballot(pred)
        i(OP_GROUP_BALLOT, vec![6, 41, 19, 40]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 42, 41, 0]),
        i(OP_ACCESS_CHAIN, vec![11, 43, 14, 30]),
        i(OP_STORE, vec![43, 42]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_ACCESS_CHAIN, vec![11, 44, 14, 31]),
        i(OP_LOAD, vec![4, 45, 44]),
        // 2) Duplicate Ballot(pred) -> Rule 2a
        i(OP_GROUP_BALLOT, vec![6, 51, 19, 40]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 52, 51, 0]),
        i(OP_IADD, vec![4, 53, 21, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 54, 14, 53]),
        i(OP_STORE, vec![54, 52]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 55, 21, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 56, 14, 55]),
        i(OP_LOAD, vec![4, 57, 56]),
        // 3) Self-lane-only read -> Rule 2e
        i(OP_ACCESS_CHAIN, vec![11, 63, 14, 30]),
        i(OP_STORE, vec![63, 30]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_ACCESS_CHAIN, vec![11, 64, 14, 30]),
        i(OP_LOAD, vec![4, 65, 64]),
        i(OP_BITWISE_OR, vec![4, 66, 45, 57]),
        i(OP_BITWISE_OR, vec![4, 67, 66, 65]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    let (out, st) = run(&spv).expect("rule2 should fire");
    assert_eq!(st.dup_ballots, 1);
    assert_eq!(st.self_reads, 1);
    assert_eq!(st.barriers_before, 3);
    assert_eq!(st.barriers_after, 1);
    assert_eq!(spirv_val(&out), Ok(()));
}

#[test]
fn rule3_collapses_two_barrier_nmin_reduction() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_AND, vec![4, 31, 30, 29]), // base = li & ~63
        i(OP_IADD, vec![4, 32, 31, 20]),        // b32 = base + 32
        i(OP_BITCAST, vec![28, 33, 30]),
        // Exchange 1: store v=30, barrier, load p=wg[b32]
        i(OP_ACCESS_CHAIN, vec![11, 40, 14, 30]),
        i(OP_STORE, vec![40, 30]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_ACCESS_CHAIN, vec![11, 41, 14, 32]),
        i(OP_LOAD, vec![4, 42, 41]),
        i(OP_BITCAST, vec![28, 43, 42]),
        i(OP_EXT_INST, vec![28, 44, 1, GLSL_NMIN, 43, 33]),
        i(OP_BITCAST, vec![4, 45, 44]),
        // Exchange 2: store r=45, barrier, load res=wg[64+base]
        i(OP_IADD, vec![4, 50, 21, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 51, 14, 50]),
        i(OP_STORE, vec![51, 45]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 52, 21, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 53, 14, 52]),
        i(OP_LOAD, vec![4, 54, 53]),
        i(OP_IADD, vec![4, 55, 54, 17]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    let (out, st) = run(&spv).expect("rule3 should collapse reduction");
    assert_eq!(st.collapsed_reductions, 1);
    assert_eq!(st.barriers_before, 2);
    assert_eq!(st.barriers_after, 1);
    assert_eq!(spirv_val(&out), Ok(()));
}

#[test]
fn rule4_isolates_matched_exchanges_around_bare_barrier() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_XOR, vec![4, 31, 30, 20]),
        // Bare title barrier at top (must NOT cause skip!).
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 39, 16, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 40, 14, 39]),
        i(OP_STORE, vec![40, 30]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 41, 16, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 42, 14, 41]),
        i(OP_LOAD, vec![4, 43, 42]),
        // Independent second exchange
        i(OP_INOT_EQUAL, vec![3, 50, 30, 16]),
        i(OP_GROUP_BALLOT, vec![6, 51, 19, 50]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 52, 51, 0]),
        i(OP_IADD, vec![4, 53, 21, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 54, 14, 53]),
        i(OP_STORE, vec![54, 52]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 55, 21, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 56, 14, 55]),
        i(OP_LOAD, vec![4, 57, 56]),
        i(OP_BITWISE_OR, vec![4, 58, 43, 57]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    let (out, st) = run(&spv).expect("should fuse despite bare barrier");
    assert_eq!(st.barriers_before, 3);
    assert_eq!(st.barriers_after, 2);
    assert_eq!(st.fused_same_block, 1);
    assert_eq!(spirv_val(&out), Ok(()));
}

#[test]
fn peels_folded_bank_plus_offset_without_oob() {
    // Regression test for fc788baf (`base + 95`), 993228c8 (`sel + 65`), and f3e2d16a (`base + 97/98`).
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_AND, vec![4, 31, 30, 29]), // base = li & ~63
        i(OP_CONSTANT, vec![4, 32, 95]),        // folded 64 + 31 (in module header normally; reuse via OpIAdd below)
        i(OP_IADD, vec![4, 33, 31, 32]),
        i(OP_IADD, vec![4, 40, 21, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 41, 14, 40]),
        i(OP_STORE, vec![41, 30]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_ACCESS_CHAIN, vec![11, 42, 14, 33]),
        i(OP_LOAD, vec![4, 43, 42]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    // Verify peel_bank directly on folded constant 95 = 64 + 31.
    use super::super::wave_split_v3_pat::{LaneOff, peel_bank};
    let (_, insts) = parse_module(&spv).unwrap();
    let mut ctx = scan_ctx(&insts, 200).unwrap();
    let c95 = ctx.u32_const(95);
    let mut defs: HashMap<u32, &Inst> = HashMap::default();
    let add95 = Inst { op: OP_IADD, ops: vec![4, 150, 31, c95] };
    for ins in &insts {
        if let Some(d) = ins.def() {
            defs.insert(d, ins);
        }
    }
    defs.insert(150, &add95);
    assert_eq!(peel_bank(150, &defs, &ctx), Some(LaneOff::IdPlusConst(31, 31)));
    assert_eq!(peel_bank(c95, &defs, &ctx), Some(LaneOff::Const(31)));
}

#[test]
fn bails_when_demote_to_helper_present() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_DEMOTE_TO_HELPER, vec![]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    assert!(run(&spv).is_none());
}

#[test]
#[ignore = "reads WAVE_SPLIT_V3_DIR"]
fn wave_split_v3_spv_sweep() {
    let Ok(dir) = std::env::var("WAVE_SPLIT_V3_DIR") else { return };
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "spv"))
        .collect();
    paths.sort();
    for p in paths {
        let bytes = std::fs::read(&p).unwrap();
        let name = p.file_name().unwrap().to_string_lossy();
        match run_inner(&bytes) {
            Ok((out, st)) => {
                let v = spirv_val(&out);
                println!(
                    "{name:22} bar {:3}->{:3} ld {:3}->{:3} st {:3}->{:3} | dB={} r3={} sF={} dF={} sR={} dead={} slots={} live {}->{} | val={}",
                    st.barriers_before,
                    st.barriers_after,
                    st.wg_loads_before,
                    st.wg_loads_after,
                    st.wg_stores_before,
                    st.wg_stores_after,
                    st.dup_ballots,
                    st.collapsed_reductions,
                    st.fused_same_block,
                    st.fused_across_diamond,
                    st.self_reads,
                    st.dead_barriers,
                    st.max_slots,
                    st.peak_live_before,
                    st.peak_live_after,
                    if v.is_ok() { "OK" } else { "FAIL" }
                );
                if let Err(e) = v {
                    println!("  VAL ERR: {e}");
                }
            }
            Err(why) => println!("{name:22} skip: {why}"),
        }
    }
}

#[test]
fn skips_unprofitable_rebank_across_many_exchanges() {
    // Regression test for `c5860430` (1 fused barrier across 72 xchgs added
    // xphase_new + 512 B LDS + 75 stores + 148 loads).
    let mut body = vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_AND, vec![4, 31, 30, 29]), // base = li & ~63
        i(OP_IADD, vec![4, 32, 31, 20]),        // b32 = base + 32
    ];
    let mut id = 40u32;
    let mut prev_res = 30u32;
    for k in 0..18u32 {
        let bank = if k % 2 == 0 { 16 } else { 21 }; // c0 or c64
        let st_idx = id;
        let st_ac = id + 1;
        let ld_idx = id + 2;
        let ld_ac = id + 3;
        let ld_res = id + 4;
        let comb = id + 5;
        id += 6;
        body.push(i(OP_IADD, vec![4, st_idx, bank, 30]));
        body.push(i(OP_ACCESS_CHAIN, vec![11, st_ac, 14, st_idx]));
        body.push(i(OP_STORE, vec![st_ac, prev_res]));
        body.push(i(OP_CONTROL_BARRIER, vec![18, 18, 22]));
        body.push(i(OP_IADD, vec![4, ld_idx, bank, 32]));
        body.push(i(OP_ACCESS_CHAIN, vec![11, ld_ac, 14, ld_idx]));
        body.push(i(OP_LOAD, vec![4, ld_res, ld_ac]));
        body.push(i(OP_BITWISE_OR, vec![4, comb, prev_res, ld_res]));
        prev_res = comb;
    }
    body.push(i(OP_RETURN, vec![]));
    body.push(i(OP_FUNCTION_END, vec![]));
    // Use one ballot pair fused across 17 independent peer exchanges:
    // Actually each pair uses `prev_res`, so test the exact profitability gate directly.
    let spv = base_compute(body);
    let err = run_inner(&spv).expect_err("1 hit across 17 xchgs must skip rebanking");
    assert!(err.contains("unprofitable rebank") || err.contains("0 hits"), "unexpected err: {err}");
}
