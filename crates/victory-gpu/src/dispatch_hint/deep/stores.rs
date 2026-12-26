//! What a program's code does through each unordered view its list names, for `crate::gpu_writes`.

use super::*;

/// How a program writes through a view, from the least to the most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum How {
    /// No store or atomic goes through it: it is read, or named and unused.
    Never,
    /// Only atomics and stores of at most one dword.
    Dwords,
    /// Stores of several dwords, or the code does not tell.
    Any,
}

/// How `p` writes through each of `slots` (`(root slot, table slot)`). One write the tracer cannot place at a constant table
/// slot makes all of them [`How::Any`].
pub(crate) fn how(p: &NativeProgram, slots: &[(u32, u32)]) -> Vec<How> {
    placed(p, slots).unwrap_or_else(|| vec![How::Any; slots.len()])
}

fn placed(p: &NativeProgram, slots: &[(u32, u32)]) -> Option<Vec<How>> {
    let ir = victory_shader::spill::build(p).ok()?;
    if ir.blocks.iter().any(|b| b.exit == Exit::Indirect) {
        return None;
    }
    let lanes = victory_shader::structure::structure(&ir).ok();
    let found = victory_shader::resource::track(&ir, &p.layout, p.stage, lanes.as_ref()).ok()?;
    let mut out = vec![How::Never; slots.len()];
    for (b, block) in ir.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if !(name.contains("store") || name.contains("atomic")) {
                continue;
            }
            match &inst.fields {
                Fields::Buffer { .. } | Fields::Image { .. } => {}
                // Workgroup memory; an export or a branch has no such name.
                Fields::Ds { gds: false, .. } => continue,
                _ => return None,
            }
            let how = if dword(name) { How::Dwords } else { How::Any };
            let mut sources = found.descriptors.iter().filter(|d| d.site == (b, i)).map(|d| &d.source).peekable();
            sources.peek()?;
            for leaf in sources.flat_map(Source::leaves) {
                let at = place(leaf, &found.scalar, p)?;
                if let Some(n) = slots.iter().position(|s| *s == (at.root, at.slot)) {
                    out[n] = out[n].max(how);
                }
            }
        }
    }
    Some(out)
}

/// A buffer instruction that writes at most four bytes.
fn dword(name: &str) -> bool {
    match name.strip_prefix("buffer_") {
        Some(n) if n.starts_with("atomic_") => !n.ends_with("_x2"),
        Some(n) => ["store_dword", "store_short", "store_short_d16_hi", "store_byte", "store_byte_d16_hi", "store_format_x"].contains(&n),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_store_of_one_dword_is_one() {
        for n in ["buffer_atomic_add", "buffer_atomic_cmpswap", "buffer_store_dword", "buffer_store_byte", "buffer_store_format_x"] {
            assert!(dword(n), "{n}");
        }
        for n in ["buffer_atomic_add_x2", "buffer_store_dwordx2", "buffer_store_dwordx4", "buffer_store_format_xyzw", "image_store", "global_store_dword"] {
            assert!(!dword(n), "{n}");
        }
    }

    /// `VICTORY_STORES_OF=<hash>:<root>:<slot>,... VICTORY_STORES_RPF=<shaders.rpf>`: how archive programs write.
    #[test]
    #[ignore = "reads the title's archive"]
    fn how_archive_programs_write() {
        let (Ok(of), Ok(rpf)) = (std::env::var("VICTORY_STORES_OF"), std::env::var("VICTORY_STORES_RPF")) else { return };
        let mut asked: Vec<(String, u32, u32)> = of
            .split(',')
            .map(|w| {
                let f: Vec<&str> = w.split(':').collect();
                (f[0].to_owned(), f[1].parse().unwrap(), f[2].parse().unwrap())
            })
            .collect();
        let data = std::fs::read(rpf).unwrap();
        let mut elsewhere = std::collections::BTreeMap::new();
        for source in victory_shaders::sources::sources(&data) {
            let Some(bytes) = source.bytes() else { continue };
            let Some(programs) = victory_shader::Container::parse(&bytes)
                .ok()
                .and_then(|c| c.part(victory_shader::FourCC::DXIL).and_then(|d| victory_shader::native::native_programs(d.data).ok()))
            else {
                continue;
            };
            for u in programs.iter().flat_map(|p| &p.used).filter(|u| u.kind == ResourceType::Uav && u.root != RootType::Table) {
                *elsewhere.entry(format!("{:?}", u.root)).or_insert(0) += 1;
            }
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            asked.retain(|a| {
                if a.0 == hash {
                    for p in &programs {
                        println!("{hash} {:?} root {} slot {}: {:?}", p.stage, a.1, a.2, how(p, &[(a.1, a.2)]));
                    }
                }
                a.0 != hash
            });
        }
        println!("UAVs that are no table entry, by root: {elsewhere:?}; not found: {asked:?}");
    }
}
