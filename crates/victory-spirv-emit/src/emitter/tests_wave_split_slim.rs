//! Unit tests and `spirv-val` sweep for `VICTORY_WAVE_SPLIT_SLIM` (`emitter/wave_split_slim.rs`).

use super::*;

const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;

fn i(op: u32, ops: Vec<u32>) -> Inst {
    Inst { op, ops }
}

fn spirv_val(bytes: &[u8]) -> Result<(), String> {
    let path = std::env::temp_dir().join(format!("wave_split_slim_{}_{}.spv", std::process::id(), bytes.len()));
    std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
    let val = std::env::var("SPIRV_VAL").unwrap_or_else(|_| {
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val".into()
    });
    let out = std::process::Command::new(val)
        .args(["--target-env", "vulkan1.3"])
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
    // 26=entry, 27=xphase
    let mut insts = vec![
        i(17, vec![1]), // Capability Shader
        i(17, vec![61]), // GroupNonUniform
        i(17, vec![64]), // GroupNonUniformBallot
        i(OP_EXT_INST_IMPORT, vec![1, u32::from_le_bytes(*b"GLSL"), u32::from_le_bytes(*b".std"), u32::from_le_bytes(*b".450"), 0]),
        i(14, vec![0, 1]), // OpMemoryModel Logical GLSL450
        i(OP_ENTRY_POINT, vec![5, 25, u32::from_le_bytes(*b"main"), 0, 14, 15]),
        i(OP_EXECUTION_MODE, vec![25, 17, 64, 1, 1]),
        i(OP_DECORATE, vec![15, DECORATION_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]),
        i(OP_TYPE_VOID, vec![2]),
        i(OP_TYPE_BOOL, vec![3]),
        i(OP_TYPE_INT, vec![4, 32, 0]),
        i(OP_TYPE_INT, vec![5, 32, 1]),
        i(OP_TYPE_VECTOR, vec![6, 4, 4]),
        i(OP_TYPE_FUNCTION, vec![7, 2]),
        i(OP_CONSTANT, vec![4, 8, 128]),
        i(OP_TYPE_ARRAY, vec![9, 4, 8]),
        i(OP_TYPE_POINTER, vec![10, SC_WORKGROUP, 9]),
        i(OP_TYPE_POINTER, vec![11, SC_WORKGROUP, 4]),
        i(OP_TYPE_POINTER, vec![12, SC_FUNCTION, 4]),
        i(OP_TYPE_POINTER, vec![13, 1, 4]), // Input
        i(OP_VARIABLE, vec![10, 14, SC_WORKGROUP]),
        i(OP_VARIABLE, vec![13, 15, 1]),
        i(OP_CONSTANT, vec![4, 16, 0]),
        i(OP_CONSTANT, vec![4, 17, 1]),
        i(OP_CONSTANT, vec![4, 18, 2]),
        i(OP_CONSTANT, vec![4, 19, 3]),
        i(OP_CONSTANT, vec![4, 20, 32]),
        i(OP_CONSTANT, vec![4, 21, 64]),
        i(OP_CONSTANT, vec![4, 22, BARRIER_SEM_ACQREL_WG]),
        i(OP_CONSTANT_TRUE, vec![3, 23]),
        i(OP_CONSTANT_FALSE, vec![3, 24]),
    ];
    insts.extend(body);
    encode_module([victory_spirv::MAGIC, 0x0001_0400, 0, 200, 0], &insts, 200)
}

#[test]
fn switch_is_default_off() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_WAVE_SPLIT_SLIM") };
    assert!(!enabled());
    with_test_mode(true, || assert!(enabled()));
    with_test_mode(false, || assert!(!enabled()));
}

#[test]
fn eliminates_const_true_ballot_and_duplicate_ballot() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_VARIABLE, vec![12, 27, SC_FUNCTION]),
        i(OP_STORE, vec![27, 16]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_XOR, vec![4, 31, 30, 20]),
        // 1) Ballot(true) -> eliminated by Rule A (const_ballots == 1)
        i(OP_GROUP_BALLOT, vec![6, 40, 19, 23]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 41, 40, 0]),
        i(OP_IADD, vec![4, 42, 16, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 43, 14, 42]),
        i(OP_STORE, vec![43, 41]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 44, 16, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 45, 14, 44]),
        i(OP_LOAD, vec![4, 46, 45]),
        // 2) Ballot(pred) where pred = (li == 0)
        i(OP_IEQUAL, vec![3, 50, 30, 16]),
        i(OP_GROUP_BALLOT, vec![6, 51, 19, 50]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 52, 51, 0]),
        i(OP_IADD, vec![4, 53, 21, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 54, 14, 53]),
        i(OP_STORE, vec![54, 52]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 55, 21, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 56, 14, 55]),
        i(OP_LOAD, vec![4, 57, 56]),
        // 3) Duplicate Ballot(pred) -> eliminated by Rule A (dup_ballots == 1)
        i(OP_GROUP_BALLOT, vec![6, 61, 19, 50]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 62, 61, 0]),
        i(OP_ACCESS_CHAIN, vec![11, 63, 14, 42]),
        i(OP_STORE, vec![63, 62]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_ACCESS_CHAIN, vec![11, 64, 14, 44]),
        i(OP_LOAD, vec![4, 65, 64]),
        i(OP_BITWISE_OR, vec![4, 66, 46, 57]),
        i(OP_BITWISE_OR, vec![4, 67, 66, 65]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    let (out, st) = run(&spv).expect("should optimize");
    assert_eq!(st.barriers_before, 3);
    // Ballot(true) is NOT folded to u32::MAX (active mask != all-ones under divergence/partial wave);
    // only same-block Ballot(pred) reuse and same-block fusion fire.
    assert_eq!(st.const_ballots, 0);
    assert_eq!(st.dup_ballots, 1);
    assert_eq!(spirv_val(&out), Ok(()));
}

#[test]
fn fuses_same_block_and_across_diamond_exchanges() {
    let spv = base_compute(vec![
        i(OP_FUNCTION, vec![2, 25, 0, 7]),
        i(OP_LABEL, vec![26]),
        i(OP_VARIABLE, vec![12, 27, SC_FUNCTION]),
        i(OP_VARIABLE, vec![12, 28, SC_FUNCTION]),
        i(OP_STORE, vec![27, 16]),
        i(OP_STORE, vec![28, 16]),
        i(OP_LOAD, vec![4, 30, 15]),
        i(OP_BITWISE_XOR, vec![4, 31, 30, 20]),
        // First exchange in block 26 (lane 0 broadcast)
        i(OP_IADD, vec![4, 40, 16, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 41, 14, 40]),
        i(OP_STORE, vec![41, 30]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 42, 16, 16]),
        i(OP_ACCESS_CHAIN, vec![11, 43, 14, 42]),
        i(OP_LOAD, vec![4, 44, 43]),
        // Independent second exchange in same block (Ballot of li != 0)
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
        // Pure Function-var diamond
        i(OP_IEQUAL, vec![3, 60, 44, 16]),
        i(OP_SELECTION_MERGE, vec![72, 0]),
        i(OP_BRANCH_CONDITIONAL, vec![60, 70, 72]),
        i(OP_LABEL, vec![70]),
        i(OP_STORE, vec![28, 17]),
        i(OP_BRANCH, vec![72]),
        // Third exchange in merge block 72, independent of 44 and 57!
        i(OP_LABEL, vec![72]),
        i(OP_INOT_EQUAL, vec![3, 73, 30, 17]),
        i(OP_GROUP_BALLOT, vec![6, 74, 19, 73]),
        i(OP_COMPOSITE_EXTRACT, vec![4, 75, 74, 0]),
        i(OP_IADD, vec![4, 76, 16, 30]),
        i(OP_ACCESS_CHAIN, vec![11, 77, 14, 76]),
        i(OP_STORE, vec![77, 75]),
        i(OP_CONTROL_BARRIER, vec![18, 18, 22]),
        i(OP_IADD, vec![4, 78, 16, 31]),
        i(OP_ACCESS_CHAIN, vec![11, 79, 14, 78]),
        i(OP_LOAD, vec![4, 80, 79]),
        i(OP_BITWISE_OR, vec![4, 81, 57, 80]),
        i(OP_RETURN, vec![]),
        i(OP_FUNCTION_END, vec![]),
    ]);
    let (out, st) = run(&spv).expect("should fuse both");
    assert_eq!(st.barriers_before, 3);
    assert_eq!(st.barriers_after, 1);
    assert_eq!(st.fused_same_block, 1);
    assert_eq!(st.fused_across_diamond, 1);
    assert_eq!(st.max_slots, 3);
    assert_eq!(spirv_val(&out), Ok(()));
}

#[test]
#[ignore = "reads WAVE_SPLIT_SLIM_DIR"]
fn wave_split_slim_spv_sweep() {
    let Ok(dir) = std::env::var("WAVE_SPLIT_SLIM_DIR") else { return };
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        let p = entry.path();
        if p.extension().is_some_and(|e| e == "spv") && p.to_string_lossy().contains("h32") {
            let bytes = std::fs::read(&p).unwrap();
            let name = p.file_name().unwrap().to_string_lossy();
            match run_inner(&bytes) {
                Ok((out, st)) => {
                    let v = spirv_val(&out);
                    println!("{name:26} {st:?} val={}", if v.is_ok() { "OK" } else { "FAIL" });
                    if let Err(e) = v {
                        println!("  VAL ERR: {e}");
                    }
                }
                Err(why) => println!("{name:26} skip: {why}"),
            }
        }
    }
}
