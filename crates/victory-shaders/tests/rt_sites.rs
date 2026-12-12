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
                    *rays.entry(checked.ray.len()).or_insert(0) += 1;
                    *entries.entry(checked.entry_op).or_insert(0) += 1;
                }
                Err(why) => failures.push(format!("{} E {:#x}: {why}", table.name, site.entry)),
            }
        }
    }
    eprintln!("programs {found} of {}, ray widths {rays:?}, ops at E {entries:?}", SHADOW32.len());
    assert_eq!(found, SHADOW32.len(), "programs of the table not in the archive");
    assert!(failures.is_empty(), "{} sites fail:\n{}", failures.len(), failures.join("\n"));
}
