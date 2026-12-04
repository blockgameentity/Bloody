//! What one SPIR-V module costs to build and read back: the header, a
//! function, a thousand constants, a body of the instructions a translated
//! shader emits, and the walk over a finished module.
//!
//! The first two are the per-module allocation cost the emitter pays on top
//! of its own work; the body is the per-instruction cost -- a fresh operand
//! list or a hash per instruction is invisible in a module with one function
//! and visible here; the walk is what `victory-spirv`'s own tests and any
//! validation pass spend.
//!
//! Run: `cargo bench -p victory-spirv`.

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionModel, MemoryModel};

/// Finishes a builder's module: `Builder::module` borrows, and `finish` takes
/// ownership, so the builder's own field is moved out here.
fn finish(builder: Builder) -> Vec<u8> {
    let Builder { module, .. } = builder;
    Module::finish(module)
}

fn main() {
    divan::main();
}

#[divan::bench]
fn header_and_a_function(bencher: divan::Bencher) {
    bencher.bench_local(|| {
        let mut b = Builder::new();
        let void = b.void();
        let function = b.function("main", void, &[], 0);
        b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[]);
        finish(b)
    });
}

#[divan::bench]
fn a_thousand_constants(bencher: divan::Bencher) {
    bencher.bench_local(|| {
        let mut b = Builder::new();
        for index in 0..1000 {
            divan::black_box(b.constant_u32(index));
        }
        finish(b)
    });
}

/// A module with this many distinct constants, each looked up again below.
///
/// The lookup is the plain case: a *hit*, asking for a constant the module
/// already holds, which is what the emitter above the builder does for every
/// literal it repeats. A cache scanned linearly per constant would be
/// quadratic in this number; a map answers each lookup on its own.
const CONSTANTS: u32 = 1024;

#[divan::bench]
fn many_constants_looked_up(bencher: divan::Bencher) {
    let mut b = Builder::new();
    for index in 0..CONSTANTS {
        divan::black_box(b.constant_u32(index));
    }
    let mut builder = b;
    bencher.bench_local(|| {
        for index in 0..CONSTANTS {
            divan::black_box(builder.constant_u32(index));
        }
    });
}

/// How many iterations of the body below one module holds.
const BODY: usize = 256;

/// A function body of the shapes a translated shader emits most: binary
/// arithmetic, a construct and an extract, a new constant, a comparison, an
/// access chain and a store -- nine instructions an iteration, each a fresh
/// operand list before this number was taken.
#[divan::bench]
fn a_body_of_instructions(bencher: divan::Bencher) {
    bencher.bench_local(|| {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        let f32_ = b.float(32);
        let v4 = b.vector(f32_, 4);
        let out_ptr = b.pointer(StorageClass::Output, v4);
        let out = b.variable(out_ptr, StorageClass::Output, None);
        b.decorate_location(out, 0);
        let in_ptr = b.pointer(StorageClass::Input, v4);
        let input = b.variable(in_ptr, StorageClass::Input, None);
        b.decorate_location(input, 0);
        let void = b.void();
        let f = b.function("main", void, &[], 0);
        let value = b.load(v4, input);
        let bool_ty = b.bool();
        let mut acc = value;
        for index in 0..BODY {
            let sum = b.fadd(v4, acc, value);
            let scaled = b.fmul(v4, sum, value);
            let component = b.composite_extract(f32_, scaled, 0);
            let splat = b.composite_construct(v4, &[component, component, component, component]);
            let index_id = b.constant_u32(index as u32);
            let flag = b.ult(bool_ty, index_id, index_id);
            let slot = b.access_chain(v4, out, &[index_id]);
            let chosen = b.select(v4, flag, scaled, acc);
            b.store(slot, chosen);
            acc = b.fsub(v4, splat, chosen);
        }
        b.return_void();
        b.end_function(f);
        b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out, input]);
        finish(b)
    });
}

#[divan::bench]
fn walking_a_finished_module(bencher: divan::Bencher) {
    let mut b = Builder::new();
    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[]);
    let module = finish(b);
    bencher.bench_local(|| divan::black_box(victory_spirv::parse::parse(&module)));
}
