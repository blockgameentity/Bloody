//! `used_all <shaders.rpf> <out>`: every resource every console program names, any root kind:
//! `<hash>\t<stage>\t<r|w><root kind><root slot>:<byte offset>,...`; kinds `t` table, `d` root descriptor,
//! `h` the resource heap (its accesses cannot be told on the CPU).

use victory_shader::native::{ResourceType, RootType};
use victory_shader::{Container, FourCC, native_programs};

fn measure(bytes: &[u8]) -> Vec<(String, Vec<String>)> {
    let Ok(c) = Container::parse(bytes) else { return Vec::new() };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return Vec::new() };
    let Ok(programs) = native_programs(dxil.data) else { return Vec::new() };
    let item = |u: &victory_shader::native::UsedResource| {
        let kind = match u.root {
            RootType::Table => 't',
            RootType::Descriptor => 'd',
            RootType::ResourceHeap => 'h',
            _ => return None,
        };
        let rw = match u.kind {
            ResourceType::Uav => 'w',
            ResourceType::Srv | ResourceType::Cbv => 'r',
            _ => return None,
        };
        Some(format!("{rw}{kind}{}:{}", u.slot, u.table_offset_dwords * 4))
    };
    programs.iter().map(|p| (victory_harness::tax_native::tag(p.stage).to_owned(), p.used.iter().filter_map(item).collect())).collect()
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let t = victory_harness::tax_native::scan_with(a[1].as_ref(), measure)?;
    let mut out = String::new();
    for (h, progs) in &t {
        for (stage, used) in progs {
            out.push_str(&format!("{h}\t{stage}\t{}\n", used.join(",")));
        }
    }
    std::fs::write(&a[2], out)?;
    Ok(())
}
