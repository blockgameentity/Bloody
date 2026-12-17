//! The walk sites of `victory_shader::rt_sites` against the title's own
//! code: every site of the 20 `CS_RTShadowTrace32*` programs must be found
//! where vodka's table puts it in our decode of the same container
//! (`docs/rt-plan.md` step 7: a site that fails keeps its walk).
//!
//! `VICTORY_RPF=<shaders.rpf> cargo nextest run -p victory-shaders --test rt_sites --run-ignored only`

use victory_shader::native::native_programs;
use victory_shader::rt_sites::{self, SHADOW32};
use victory_shader::{Container, FourCC};
use victory_shaders::sources::sources;

#[test]
#[ignore = "reads the title's shaders.rpf (VICTORY_RPF)"]
fn every_shadow_site_is_where_the_table_says() {
    let archive = std::env::var("VICTORY_RPF").expect("VICTORY_RPF");
    let data = std::fs::read(&archive).expect("archive");
    let mut found = 0;
    let mut failures = Vec::new();
    let mut rays = std::collections::BTreeMap::new();
    let mut entries = std::collections::BTreeMap::new();
    for src in sources(&data) {
        let Some(bytes) = src.bytes() else { continue };
        let ours = u64::from_str_radix(&victory_shaders::names::hash16(&bytes), 16).expect("hex");
        let Some(table) = rt_sites::of(ours) else { continue };
        let container = Container::parse(&bytes).expect("container");
        let dxil = container.part(FourCC::DXIL).expect("DXIL part");
        let programs = native_programs(dxil.data).expect("native programs");
        let p = programs.first().expect("one program");
        let ir = victory_shader::ir::build(&p.code, p.wave64, p.vgprs).expect("IR");
        let raw = victory_shader::gfx10::decode(&p.code).expect("decode");
        found += 1;
        for (site, verdict) in table.sites.iter().zip(rt_sites::check(table, &ir, &raw)) {
            match verdict {
                Ok(checked) => {
                    validate_lowering(site, table.views, &checked);
                    *rays.entry(checked.ray.len()).or_insert(0) += 1;
                    *entries.entry(checked.entry_op).or_insert(0) += 1;
                }
                Err(why) => failures.push(format!("{} E {:#x}: {why}", table.name, site.entry)),
            }
        }
    }
    eprintln!(
        "programs {found} of {}, ray widths {rays:?}, ops at E {entries:?}",
        SHADOW32.len()
    );
    assert_eq!(found, SHADOW32.len(), "programs of the table not in the archive");
    assert!(
        failures.is_empty(),
        "{} sites fail:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn validate_lowering(site: &rt_sites::Site, views: &[u8], checked: &rt_sites::Checked) {
    use victory_spirv::{
        builder::Builder,
        enums::StorageClass,
        ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel},
    };
    use victory_spirv_emit::{
        rt_site::{Binding, Fields},
        rt_walk,
        validate::{Validity, validate},
    };
    let binding = Binding::new(site, views, checked).expect("unsupported node operands");
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    rt_walk::declare(&mut b, false);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let rq = b.type_ray_query();
    let query = b.variable(rq, StorageClass::Private, None);
    let i = b.int(32, true);
    let sink = b.variable(i, StorageClass::Private, None);
    let void = b.void();
    let fun = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, fun.id, "main", &[query, sink]);
    b.execution_mode(fun.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let address = b.constant_u64(0x7000_0000_0000);
    let (hit, writes) = binding.lower(
        &mut b,
        query,
        address,
        |b, r| b.constant_i32(i32::from(r)),
        &mut |b, _| b.constant_bool(false),
    );
    assert_eq!(writes.len(), site.outputs.len());
    for ((reg, value), &(expected, _)) in writes.into_iter().zip(site.outputs) {
        assert_eq!(reg, expected);
        b.store(sink, value);
    }
    let fields = Fields::empty(&mut b).commit(&mut b, &hit);
    for value in [fields.geometry, fields.contribution, fields.primitive] {
        let v = b.bitcast(i, value);
        b.store(sink, v);
    }
    b.return_void();
    b.end_function(fun);
    match validate(&b.module.finish()) {
        Validity::Valid => {}
        Validity::Unavailable => panic!("spirv-val required for site validation"),
        Validity::Invalid(why) => panic!("site {:#x} {why}", site.entry),
    }
}
