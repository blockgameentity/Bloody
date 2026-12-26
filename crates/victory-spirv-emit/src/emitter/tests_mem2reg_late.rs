//! `emitter/mem2reg_late.rs`: which locals go, which stay, and the module stays valid.
use rayon::prelude::*;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, load_bytes};
use rspirv::spirv::*;

use super::mem2reg_late::run;
use super::tests::validate;
use super::tests_ref::split::{assert_covers, mine, split_tests};

struct Fixture {
    b: Builder,
    u32_ty: u32,
    local: u32,
    sink: u32,
    cond: u32,
    one: u32,
    two: u32,
}

/// A compute `main` with its entry block open; `sink` is a storage buffer word, `cond` a runtime bool.
fn fixture() -> Fixture {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let u32_ty = b.type_int(32, 0);
    let bool_ty = b.type_bool();
    let local = b.type_pointer(None, StorageClass::Function, u32_ty);
    let block = b.type_struct([u32_ty]);
    b.decorate(block, Decoration::Block, []);
    b.member_decorate(block, 0, Decoration::Offset, [rspirv::dr::Operand::LiteralBit32(0)]);
    let block_ptr = b.type_pointer(None, StorageClass::StorageBuffer, block);
    let word_ptr = b.type_pointer(None, StorageClass::StorageBuffer, u32_ty);
    let buffer = b.variable(block_ptr, None, StorageClass::StorageBuffer, None);
    b.decorate(buffer, Decoration::DescriptorSet, [rspirv::dr::Operand::LiteralBit32(0)]);
    b.decorate(buffer, Decoration::Binding, [rspirv::dr::Operand::LiteralBit32(0)]);
    let zero = b.constant_bit32(u32_ty, 0);
    let one = b.constant_bit32(u32_ty, 1);
    let two = b.constant_bit32(u32_ty, 2);
    let ft = b.type_function(void, []);
    let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
    b.entry_point(ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]);
    b.begin_block(None).unwrap();
    let sink = b.access_chain(word_ptr, None, buffer, [zero]).unwrap();
    let word = b.load(u32_ty, None, sink, None, []).unwrap();
    let cond = b.i_equal(bool_ty, None, word, one).unwrap();
    // `OpVariable`s must come first in the block: `var` puts them there.
    Fixture { b, u32_ty, local, sink, cond, one, two }
}

impl Fixture {
    fn var(&mut self, init: Option<u32>) -> u32 {
        let id = self.b.id();
        let mut ops = vec![rspirv::dr::Operand::StorageClass(StorageClass::Function)];
        ops.extend(init.map(rspirv::dr::Operand::IdRef));
        let var = rspirv::dr::Instruction::new(Op::Variable, Some(self.local), Some(id), ops);
        self.b.insert_into_block(rspirv::dr::InsertPoint::Begin, var).unwrap();
        id
    }

    /// `if (cond) { store(var, two) }`, leaving the merge block open.
    fn store_in_arm(&mut self, var: u32) {
        let (arm, merge) = (self.b.id(), self.b.id());
        self.b.selection_merge(merge, SelectionControl::NONE).unwrap();
        self.b.branch_conditional(self.cond, arm, merge, []).unwrap();
        self.b.begin_block(Some(arm)).unwrap();
        self.b.store(var, self.two, None, []).unwrap();
        self.b.branch(merge).unwrap();
        self.b.begin_block(Some(merge)).unwrap();
    }

    fn sink_local(&mut self, var: u32) {
        let v = self.b.load(self.u32_ty, None, var, None, []).unwrap();
        self.b.store(self.sink, v, None, []).unwrap();
    }

    fn finish(mut self) -> Vec<u8> {
        self.b.ret().unwrap();
        self.b.end_function().unwrap();
        let bytes: Vec<u8> = self.b.module().assemble().into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(validate(&bytes), None);
        bytes
    }
}

/// The promoted module, valid; how many instructions of `op` its functions hold.
fn count(bytes: &[u8], op: Op) -> usize {
    assert_eq!(validate(bytes), None);
    let m = load_bytes(bytes).unwrap();
    m.functions.iter().flat_map(|f| f.all_inst_iter()).filter(|i| i.class.opcode == op).count()
}

#[test]
fn a_local_written_in_one_arm_becomes_a_phi() {
    let mut f = fixture();
    let var = f.var(None);
    f.b.store(var, f.one, None, []).unwrap();
    f.store_in_arm(var);
    f.sink_local(var);
    let out = run(&f.finish()).expect("promoted");
    assert_eq!((count(&out, Op::Variable), count(&out, Op::Phi)), (0, 1));
    assert_eq!((count(&out, Op::Load), count(&out, Op::Store)), (1, 1), "only the buffer's are left");
}

#[test]
fn a_local_some_path_reads_unwritten_stays() {
    let mut f = fixture();
    let var = f.var(None);
    f.store_in_arm(var);
    f.sink_local(var);
    assert_eq!(run(&f.finish()), None);
}

#[test]
fn a_function_without_an_effect_keeps_its_locals() {
    let mut f = fixture();
    let var = f.var(Some(f.one));
    f.store_in_arm(var);
    f.b.load(f.u32_ty, None, var, None, []).unwrap();
    assert_eq!(run(&f.finish()), None);
}

#[test]
fn new_phis_follow_the_blocks_own() {
    let mut f = fixture();
    let var = f.var(Some(f.one));
    let (left, right, merge) = (f.b.id(), f.b.id(), f.b.id());
    f.b.selection_merge(merge, SelectionControl::NONE).unwrap();
    f.b.branch_conditional(f.cond, left, right, []).unwrap();
    f.b.begin_block(Some(left)).unwrap();
    f.b.store(var, f.two, None, []).unwrap();
    f.b.branch(merge).unwrap();
    f.b.begin_block(Some(right)).unwrap();
    f.b.branch(merge).unwrap();
    f.b.begin_block(Some(merge)).unwrap();
    let own = f.b.phi(f.u32_ty, None, [(f.two, left), (f.one, right)]).unwrap();
    f.b.store(f.sink, own, None, []).unwrap();
    f.sink_local(var);
    let out = run(&f.finish()).expect("promoted");
    assert_eq!((count(&out, Op::Variable), count(&out, Op::Phi)), (0, 2));
    let m = load_bytes(&out).unwrap();
    let last = m.functions[0].blocks.last().unwrap();
    assert_eq!(last.instructions[0].result_id, Some(own));
}

/// The continue block of a loop that always leaves on its first trip is unreachable, and still a predecessor of
/// the header, which here is also the join of a selection: a phi there cannot give it a value, so the local stays.
#[test]
fn a_join_with_an_unreachable_predecessor_gets_no_phi() {
    let mut f = fixture();
    let var = f.var(Some(f.one));
    let (then, other, header, body, next, merge) = (f.b.id(), f.b.id(), f.b.id(), f.b.id(), f.b.id(), f.b.id());
    f.b.selection_merge(header, SelectionControl::NONE).unwrap();
    f.b.branch_conditional(f.cond, then, other, []).unwrap();
    f.b.begin_block(Some(then)).unwrap();
    f.b.store(var, f.two, None, []).unwrap();
    f.b.branch(header).unwrap();
    f.b.begin_block(Some(other)).unwrap();
    f.b.branch(header).unwrap();
    f.b.begin_block(Some(header)).unwrap();
    f.sink_local(var);
    f.b.loop_merge(merge, next, LoopControl::NONE, []).unwrap();
    f.b.branch(body).unwrap();
    f.b.begin_block(Some(body)).unwrap();
    f.b.branch(merge).unwrap();
    f.b.begin_block(Some(next)).unwrap();
    f.b.branch(header).unwrap();
    f.b.begin_block(Some(merge)).unwrap();
    f.sink_local(var);
    f.sink_local(var);
    let bytes = f.finish();
    assert_eq!(run(&bytes), None);
}

/// Every module of a folder through the pass: each changed one is valid.
#[test]
#[ignore = "needs SPIRV_CORPUS=<dir of *.spv>; SPIRV_CORPUS_OUT=<dir> also writes the results"]
fn corpus() {
    use crate::validate::{Validity, validate_subprocess};
    let dir = std::env::var("SPIRV_CORPUS").expect("SPIRV_CORPUS");
    let out_dir = std::env::var("SPIRV_CORPUS_OUT").ok();
    let files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    let changed: usize = files
        .par_iter()
        .map(|f| {
            let bytes = std::fs::read(f).unwrap();
            let out = run(&bytes);
            if let Some(out) = &out {
                assert_eq!(validate_subprocess(out), Validity::Valid, "{}", f.display());
            }
            if let Some(dir) = &out_dir {
                let to = std::path::Path::new(dir).join(f.file_name().unwrap());
                std::fs::write(to, out.as_deref().unwrap_or(&bytes)).unwrap();
            }
            usize::from(out.is_some())
        })
        .sum();
    println!("{} modules, {changed} changed, every changed one valid", files.len());
}

/// The title's programs as translated with the default switches: each is valid, and a second translation gives
/// the same bytes (new ids must not follow a hash map's order: pipeline caches key on the module).
/// Every 400th container; `DEFAULTS_EVERY=<n>` changes that. Skips without the archive. The parts split the programs,
/// so the ray-tracing resolves (neighbours in the archive, and most of the time) are in parts of their own.
fn archive_programs(part: usize, parts: usize) {
    use victory_shader::native::native_programs;
    use victory_shader::{Container, FourCC};
    let Some(data) = super::archdiff::archive::open() else { return };
    let every: usize = std::env::var("DEFAULTS_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let records: Vec<_> = victory_game::sgd5::records(&data).step_by(every).collect();
    let programs: Vec<_> = records
        .par_iter()
        .filter_map(|r| {
            let bytes = r.unpack()?;
            let c = Container::parse(&bytes).ok()?;
            let programs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            Some(programs.into_iter().map(|p| (r.name.unwrap_or("?").to_owned(), p)).collect::<Vec<_>>())
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect();
    // Several parts run at once: none keeps the archive's 400 MB while it translates.
    drop(records);
    drop(data);
    assert!(!programs.is_empty());
    let own: Vec<_> = programs.iter().enumerate().filter(|(index, _)| mine(*index, part, parts)).map(|(_, p)| p).collect();
    let seen = own.par_iter().filter(|(name, p)| check_defaults(name, p)).count();
    println!("{seen} of {} programs, part {part} of {parts}", programs.len());
    assert!(seen > 0 || own.is_empty());
}

/// The second translation runs beside the first and its validation: one after the other, the largest program alone
/// would set the length of the test.
fn check_defaults(name: &str, p: &victory_shader::native::NativeProgram) -> bool {
    use crate::validate::{Validity, validate_subprocess};
    let (a, b) = rayon::join(
        || {
            let a = crate::driver::translate_program(p).ok()?;
            assert_eq!(validate_subprocess(&a.spirv), Validity::Valid, "{name} {:?}", p.stage);
            Some(a)
        },
        || crate::driver::translate_program(p),
    );
    let Some(a) = a else { return false };
    let b = b.expect("translated once");
    assert!(a.spirv == b.spirv, "{name} {:?}: two translations differ", p.stage);
    true
}

split_tests!(archive_programs, PARTS:
    archive_programs_translate_to_one_valid_module_with_the_defaults_0 = 0,
    archive_programs_translate_to_one_valid_module_with_the_defaults_1 = 1,
    archive_programs_translate_to_one_valid_module_with_the_defaults_2 = 2,
    archive_programs_translate_to_one_valid_module_with_the_defaults_3 = 3,
);

#[test]
fn the_parts_cover_every_archive_program_once() {
    // The archive's program count follows `DEFAULTS_EVERY`: any count is split without a gap.
    assert_covers(PARTS, 1000);
}
