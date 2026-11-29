//! What one SPIR-V module costs to build and read back: the header, a
//! function, a thousand constants, and the walk over a finished module.
//!
//! The first two are the per-shader allocation cost the emitter pays on top
//! of its own work; the walk is what `victory-spirv`'s own tests and any
//! validation pass spend. This is the number a `Scratch` arena would have to
//! beat.
//!
//! Run: `cargo bench -p victory-spirv`.

use victory_spirv::builder::Builder;
use victory_spirv::module::Module;
use victory_spirv::ops::ExecutionModel;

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

#[divan::bench]
fn walking_a_finished_module(bencher: divan::Bencher) {
    let mut b = Builder::new();
    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[]);
    let module = finish(b);
    bencher.bench_local(|| divan::black_box(victory_spirv::parse::parse(&module)));
}
