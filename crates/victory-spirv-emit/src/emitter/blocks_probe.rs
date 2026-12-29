//! Temporarily: does a two-block module validate?

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

#[test]
fn two_blocks_validate() {
    let module = crate::module::Module::new(crate::module::Stage::Compute);
    let words = module.finish("main", |b: &mut Builder, function| {
        let i32_ = b.int(32, true);
        let ptr = b.pointer(StorageClass::Function, i32_);
        let var = b.id();
        b.declare_variable(function.entry.label, ptr, var);
        let one = b.constant_i32(1);
        b.store(var, one);
        // Reserve both blocks' ids, then write labels and bodies interleaved.
        let a = b.reserve_label();
        let c = b.reserve_label();
        b.return_void();
        b.label(a.label);
        b.return_void();
        b.label(c.label);
        b.return_void();
        let _: Id = a.label;
        b.end_function(function);
    });
    let path = std::env::temp_dir().join(format!("probe-{}.spv", std::process::id()));
    std::fs::write(&path, &words).unwrap();
    let verdict = crate::validate::validate(&words);
    let _ = std::fs::remove_file(&path);
    if let crate::validate::Validity::Invalid(why) = verdict { panic!("spirv-val: {why}") }
}
