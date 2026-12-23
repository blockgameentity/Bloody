use super::{mem2reg::run, tests::validate};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Module, Operand::IdRef, load_bytes};
use rspirv::spirv::*;

struct Fixture {
    b: Builder,
    ty: u32,
    ptr: u32,
    sink: u32,
    one: u32,
    two: u32,
    yes: u32,
    entry: u32,
}

fn fixture() -> Fixture {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let ty = b.type_int(32, 0);
    let ptr = b.type_pointer(None, StorageClass::Function, ty);
    let private = b.type_pointer(None, StorageClass::Private, ty);
    let sink = b.variable(private, None, StorageClass::Private, None);
    let one = b.constant_bit32(ty, 1);
    let two = b.constant_bit32(ty, 2);
    let boolean = b.type_bool();
    let yes = b.constant_true(boolean);
    let ft = b.type_function(void, []);
    let main = b
        .begin_function(void, None, FunctionControl::NONE, ft)
        .unwrap();
    b.entry_point(ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]);
    let entry = b.begin_block(None).unwrap();
    Fixture {
        b,
        ty,
        ptr,
        sink,
        one,
        two,
        yes,
        entry,
    }
}

fn finish(mut b: Builder) -> Module {
    b.ret().unwrap();
    b.end_function().unwrap();
    let bytes: Vec<_> = b
        .module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(validate(&bytes), None);
    let out = run(&bytes).expect("optimized");
    assert_eq!(validate(&out), None);
    assert_eq!(run(&bytes).unwrap(), out);
    load_bytes(out).unwrap()
}

#[test]
fn diamond_preserves_edge_values_and_unsafe_locals() {
    let Fixture {
        mut b,
        ty,
        ptr,
        sink,
        one,
        two,
        yes,
        entry,
    } = fixture();
    let reg = b.variable(ptr, None, StorageClass::Function, Some(one));
    let partial = b.variable(ptr, None, StorageClass::Function, None);
    let volatile = b.variable(ptr, None, StorageClass::Function, Some(one));
    b.name(reg, "register");
    let arm = b.id();
    let merge = b.id();
    b.selection_merge(merge, SelectionControl::NONE).unwrap();
    b.branch_conditional(yes, arm, merge, []).unwrap();
    b.begin_block(Some(arm)).unwrap();
    for var in [reg, partial] {
        b.store(var, two, None, []).unwrap();
    }
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    for (var, access) in [
        (reg, None),
        (partial, None),
        (volatile, Some(MemoryAccess::VOLATILE)),
    ] {
        let v = b.load(ty, None, var, access, []).unwrap();
        b.store(sink, v, None, []).unwrap();
    }
    let m = finish(b);
    let block = &m.functions[0].blocks[2];
    let phi = &block.instructions[0];
    assert_eq!(phi.class.opcode, Op::Phi);
    assert_eq!(
        phi.operands,
        [IdRef(one), IdRef(entry), IdRef(two), IdRef(arm)]
    );
    assert_eq!(
        block.instructions[1].operands,
        [IdRef(sink), IdRef(phi.result_id.unwrap())]
    );
    assert!(m.debug_names.is_empty());
    assert_eq!(
        block
            .instructions
            .iter()
            .filter(|i| i.class.opcode == Op::Load)
            .count(),
        2
    );
}

#[test]
fn loop_keeps_live_recurrence_and_sweeps_dead_cycle() {
    let Fixture {
        mut b,
        ty,
        ptr,
        sink,
        one,
        two,
        yes,
        entry,
    } = fixture();
    let live = b.variable(ptr, None, StorageClass::Function, Some(one));
    let dead = b.variable(ptr, None, StorageClass::Function, Some(two));
    let header = b.id();
    let cont = b.id();
    let exit = b.id();
    b.branch(header).unwrap();
    b.begin_block(Some(header)).unwrap();
    let x = b.load(ty, None, live, None, []).unwrap();
    let y = b.load(ty, None, dead, None, []).unwrap();
    b.loop_merge(exit, cont, LoopControl::NONE, []).unwrap();
    b.branch_conditional(yes, exit, cont, []).unwrap();
    b.begin_block(Some(cont)).unwrap();
    let next = b.i_add(ty, None, x, one).unwrap();
    let unused = b.i_mul(ty, None, y, two).unwrap();
    b.store(live, next, None, []).unwrap();
    b.store(dead, unused, None, []).unwrap();
    b.branch(header).unwrap();
    b.begin_block(Some(exit)).unwrap();
    b.store(sink, x, None, []).unwrap();
    let m = finish(b);
    let f = &m.functions[0];
    let phi = &f.blocks[1].instructions[0];
    assert_eq!(phi.class.opcode, Op::Phi);
    assert_eq!(
        phi.operands,
        [IdRef(one), IdRef(entry), IdRef(next), IdRef(cont)]
    );
    assert_eq!(
        f.blocks[2].instructions[0].operands[0],
        IdRef(phi.result_id.unwrap())
    );
    assert_eq!(
        f.all_inst_iter()
            .filter(|i| i.class.opcode == Op::Phi)
            .count(),
        1
    );
    assert!(
        !f.all_inst_iter()
            .any(|i| matches!(i.class.opcode, Op::Variable | Op::Load | Op::IMul))
    );
}

#[test]
fn struct_local_promotes_to_phi() {
    let Fixture {
        mut b,
        ty,
        sink,
        one,
        two,
        yes,
        entry,
        ..
    } = fixture();
    let st = b.type_struct([ty, ty]);
    let st_ptr = b.type_pointer(None, StorageClass::Function, st);
    let local = b.variable(st_ptr, None, StorageClass::Function, None);
    let init = b.composite_construct(st, None, [one, two]).unwrap();
    let updated = b.composite_construct(st, None, [two, one]).unwrap();
    b.store(local, init, None, []).unwrap();
    let arm = b.id();
    let merge = b.id();
    b.selection_merge(merge, SelectionControl::NONE).unwrap();
    b.branch_conditional(yes, arm, merge, []).unwrap();
    b.begin_block(Some(arm)).unwrap();
    b.store(local, updated, None, []).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    let loaded = b.load(st, None, local, None, []).unwrap();
    let first = b.composite_extract(ty, None, loaded, [0]).unwrap();
    b.store(sink, first, None, []).unwrap();

    let m = finish(b);
    let f = &m.functions[0];
    let phi = &f.blocks[2].instructions[0];
    assert_eq!(phi.class.opcode, Op::Phi);
    assert_eq!(phi.result_type, Some(st));
    assert_eq!(
        phi.operands,
        [IdRef(init), IdRef(entry), IdRef(updated), IdRef(arm)]
    );
    assert!(
        !f.all_inst_iter()
            .any(|i| matches!(i.class.opcode, Op::Variable | Op::Load))
    );
}

#[test]
fn unreachable_block_keeps_loaded_local_and_drops_dead_store() {
    let Fixture {
        mut b,
        ty,
        ptr,
        sink,
        one,
        two,
        yes,
        entry,
    } = fixture();
    let dead_store_var = b.variable(ptr, None, StorageClass::Function, Some(one));
    let dead_load_var = b.variable(ptr, None, StorageClass::Function, Some(one));
    let arm = b.id();
    let merge = b.id();
    let dead = b.id();
    b.selection_merge(merge, SelectionControl::NONE).unwrap();
    b.branch_conditional(yes, arm, merge, []).unwrap();
    b.begin_block(Some(arm)).unwrap();
    b.store(dead_store_var, two, None, []).unwrap();
    b.store(dead_load_var, two, None, []).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    let v1 = b.load(ty, None, dead_store_var, None, []).unwrap();
    let v2 = b.load(ty, None, dead_load_var, None, []).unwrap();
    let sum = b.i_add(ty, None, v1, v2).unwrap();
    b.store(sink, sum, None, []).unwrap();
    b.ret().unwrap();
    // Unreachable block with a dead store to dead_store_var and a load of dead_load_var.
    b.begin_block(Some(dead)).unwrap();
    b.store(dead_store_var, one, None, []).unwrap();
    let _dead_v = b.load(ty, None, dead_load_var, None, []).unwrap();
    b.unreachable().unwrap();
    b.end_function().unwrap();

    // Assemble directly because finish() appends an extra OpReturn.
    let bytes: Vec<_> = b
        .module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(validate(&bytes), None);
    let out = run(&bytes).expect("optimized");
    assert_eq!(validate(&out), None);
    let m = load_bytes(out).unwrap();
    let f = &m.functions[0];
    // Only dead_load_var survives; dead_store_var is promoted (and its unreachable store dropped).
    assert_eq!(
        f.blocks[0]
            .instructions
            .iter()
            .filter(|i| i.class.opcode == Op::Variable)
            .count(),
        1
    );
    assert_eq!(
        f.blocks[2].instructions[0].class.opcode,
        Op::Phi,
        "merge block should receive phi for promoted local"
    );
    assert_eq!(
        f.blocks[2].instructions[0].operands,
        [IdRef(one), IdRef(entry), IdRef(two), IdRef(arm)]
    );
    assert!(
        !f.blocks[3]
            .instructions
            .iter()
            .any(|i| i.class.opcode == Op::Store)
    );
}

