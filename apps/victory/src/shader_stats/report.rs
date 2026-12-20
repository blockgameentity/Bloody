//! Rows of the result table: a measured pipeline joined with the console
//! program and the SPIR-V cost of each of its stages. No device, no files
//! (the I/O is in `mod.rs`).

use std::collections::HashMap;

use serde_json::{Value, json};
use victory_vulkan::shader_stats::table::{Row, count_sass_lines};
use victory_vulkan::shader_stats::{ExecutableStats, stage_names};

use super::select::Target;

/// `(instructions, code bytes)`.
pub type Size = (u64, u64);

/// What the console and our translator made of one stage, by stage hash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartCost {
    pub native: Option<Size>,
    pub spirv: Option<Size>,
}

/// What the driver did with a pipeline.
pub enum Outcome {
    /// Its executables, and the reasons it would not give statistics for some.
    Measured(Vec<ExecutableStats>, Vec<&'static str>),
    /// Not made: why (a refusal, a limit, no device path).
    Failed(String),
}

const VERTEX: u32 = 0x1;
const FRAGMENT: u32 = 0x10;
const COMPUTE: u32 = 0x20;
const TASK: u32 = 0x40;
const MESH: u32 = 0x80;

/// The stage kind (`compute`, `mesh`, ...) an executable's `VkShaderStageFlags` runs.
fn kind_of(stages: u32) -> &'static str {
    if stages & MESH != 0 {
        "mesh"
    } else if stages & FRAGMENT != 0 {
        "pixel"
    } else if stages & COMPUTE != 0 {
        "compute"
    } else if stages & TASK != 0 {
        "task"
    } else if stages & VERTEX != 0 {
        "vertex"
    } else {
        ""
    }
}

/// The hash of the stage of `target` an executable of `stages` is.
fn hash_for<'a>(target: &'a Target, stages: u32) -> &'a str {
    let kind = kind_of(stages);
    target
        .parts
        .iter()
        .find(|c| c.kind == kind)
        .or_else(|| target.parts.first())
        .map_or("", |c| c.hash.as_str())
}

fn name_of(target: &Target) -> String {
    let names: Vec<&str> = target.parts.iter().map(|c| c.name.as_str()).filter(|n| !n.is_empty()).collect();
    names.join("+")
}

fn base(target: &Target, c: PartCost) -> Row {
    Row {
        pipeline: target.key.clone(),
        kind: if target.is_compute() { "compute" } else { "graphics" }.to_owned(),
        name: name_of(target),
        native_insts: c.native.map(|s| s.0),
        native_bytes: c.native.map(|s| s.1),
        spirv_insts: c.spirv.map(|s| s.0),
        spirv_bytes: c.spirv.map(|s| s.1),
        ..Row::default()
    }
}

/// The costs of every stage of `target` added up: what a row of a pipeline with no executable says.
fn summed(target: &Target, costs: &HashMap<String, PartCost>) -> PartCost {
    let add = |a: Option<Size>, b: Option<Size>| match (a, b) {
        (Some(a), Some(b)) => Some((a.0 + b.0, a.1 + b.1)),
        (a, b) => a.or(b),
    };
    target.parts.iter().filter_map(|c| costs.get(&c.hash)).fold(PartCost::default(), |t, c| PartCost { native: add(t.native, c.native), spirv: add(t.spirv, c.spirv) })
}

/// The instructions of a text representation that is an SASS listing.
fn counted(e: &ExecutableStats) -> Option<u64> {
    e.representations.iter().filter_map(|r| r.text()).map(|t| count_sass_lines(&t)).find(|n| *n > 0)
}

/// One row per executable of `target`; one row holding the reason when it
/// was not measured.
pub fn rows(target: &Target, costs: &HashMap<String, PartCost>, outcome: &Outcome) -> Vec<Row> {
    match outcome {
        Outcome::Failed(why) => vec![Row { status: why.clone(), ..base(target, summed(target, costs)) }],
        Outcome::Measured(execs, errors) if execs.is_empty() => {
            let why = errors.first().copied().unwrap_or("the driver gave no executables");
            vec![Row { status: why.to_owned(), ..base(target, summed(target, costs)) }]
        }
        Outcome::Measured(execs, _) => execs
            .iter()
            .map(|e| {
                let mut r = base(target, costs.get(hash_for(target, e.stages)).copied().unwrap_or_default());
                r.executable = e.name.clone();
                r.index = Some(u64::from(e.index));
                r.stages = stage_names(e.stages);
                r.subgroup = (e.subgroup != 0).then_some(u64::from(e.subgroup));
                r.counters = e.counters;
                if let Some(n) = counted(e) {
                    r.sass_insts = Some(n);
                    r.sass_src = "text".to_owned();
                }
                r.status = "ok".to_owned();
                r.with_instruction_estimate()
            })
            .collect(),
    }
}

/// `old` with the rows of every pipeline in `new` replaced: a second
/// invocation adds to the file instead of discarding the first.
pub fn merge(old: Vec<Row>, new: &[Row]) -> Vec<Row> {
    let mut out: Vec<Row> = old.into_iter().filter(|o| !new.iter().any(|n| n.pipeline == o.pipeline)).collect();
    out.extend(new.iter().cloned());
    out
}

fn opt(v: Option<u64>) -> Value {
    v.map_or(Value::Null, Value::from)
}

pub fn row_json(r: &Row) -> Value {
    let c = &r.counters;
    json!({
        "pipeline": r.pipeline, "kind": r.kind, "name": r.name, "executable": r.executable,
        "index": opt(r.index), "stages": r.stages, "subgroup": opt(r.subgroup),
        "native_insts": opt(r.native_insts), "native_bytes": opt(r.native_bytes),
        "spirv_insts": opt(r.spirv_insts), "spirv_bytes": opt(r.spirv_bytes),
        "regs": opt(c.regs), "binary_bytes": opt(c.binary), "sass_insts": opt(r.sass_insts), "sass_src": r.sass_src,
        "stack_bytes": opt(c.stack), "local_bytes": opt(c.local), "scratch_bytes": opt(c.scratch),
        "shared_bytes": opt(c.shared), "vgprs": opt(c.vgprs), "sgprs": opt(c.sgprs),
        "spilled_vgprs": opt(c.spilled_vgprs), "spilled_sgprs": opt(c.spilled_sgprs),
        "status": r.status,
    })
}

/// SPIR-V execution model of the first entry point: 0 vertex, 4 fragment,
/// 5 compute, 5364 task, 5365 mesh.
pub fn execution_model(spirv: &[u8]) -> Option<u32> {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 5;
    while at < words.len() {
        let (op, len) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if len == 0 {
            return None;
        }
        if op == 15 {
            return words.get(at + 1).copied();
        }
        at += len;
    }
    None
}

/// The stage kind of an execution model.
pub fn kind_of_model(model: u32) -> &'static str {
    match model {
        0 => "vertex",
        4 => "pixel",
        5 => "compute",
        5364 => "task",
        5365 => "mesh",
        _ => "?",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_board::parse::Comp;
    use victory_vulkan::shader_stats::Counters;
    use victory_vulkan::shader_stats::Representation;

    fn target(label_parts: &[(&str, &str, &str)]) -> Target {
        let parts: Vec<Comp> = label_parts.iter().map(|(k, h, n)| Comp { kind: (*k).into(), hash: (*h).into(), name: (*n).into() }).collect();
        Target { key: parts.iter().map(|c| c.hash.clone()).collect::<Vec<_>>().join("+"), label: String::new(), parts, ms_frame: None }
    }

    fn exec(stages: u32, regs: u64, binary: u64) -> ExecutableStats {
        ExecutableStats {
            index: 0,
            name: "X".into(),
            subgroup: 32,
            stages,
            counters: Counters { regs: Some(regs), binary: Some(binary), ..Counters::default() },
            ..ExecutableStats::default()
        }
    }

    fn costs() -> HashMap<String, PartCost> {
        HashMap::from([
            ("m".to_owned(), PartCost { native: Some((100, 800)), spirv: Some((900, 4000)) }),
            ("p".to_owned(), PartCost { native: Some((50, 400)), spirv: Some((300, 1600)) }),
        ])
    }

    #[test]
    fn each_executable_gets_the_costs_of_its_own_stage() {
        let t = target(&[("mesh", "m", "MS_A"), ("pixel", "p", "PS_B")]);
        let out = Outcome::Measured(vec![exec(MESH, 40, 1600), exec(FRAGMENT, 64, 3200)], vec![]);
        let rows = rows(&t, &costs(), &out);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].native_insts, rows[0].spirv_insts, rows[0].stages.as_str()), (Some(100), Some(900), "MESH"));
        assert_eq!((rows[1].native_insts, rows[1].spirv_insts, rows[1].stages.as_str()), (Some(50), Some(300), "FRAGMENT"));
        assert_eq!((rows[1].sass_insts, rows[1].sass_src.as_str(), rows[1].subgroup), (Some(200), "est", Some(32)));
        assert_eq!((rows[0].kind.as_str(), rows[0].name.as_str(), rows[0].status.as_str()), ("graphics", "MS_A+PS_B", "ok"));
        assert_eq!(rows[0].pipeline, "m+p");
    }

    #[test]
    fn a_text_listing_beats_the_estimate() {
        let t = target(&[("compute", "m", "CS_X")]);
        let mut e = exec(COMPUTE, 96, 43008);
        e.representations.push(Representation {
            name: "SASS".into(),
            is_text: true,
            data: b"/*0000*/ MOV R1, R2 ;\n/*0010*/ EXIT ;\n\0".to_vec(),
            ..Representation::default()
        });
        let rows = rows(&t, &costs(), &Outcome::Measured(vec![e], vec![]));
        assert_eq!((rows[0].sass_insts, rows[0].sass_src.as_str()), (Some(2), "text"));
        assert_eq!(rows[0].kind, "compute");
        assert!(rows[0].sass_per_native().unwrap() < 0.1);
    }

    #[test]
    fn a_failure_is_one_row_that_says_why() {
        let t = target(&[("compute", "m", "CS_X")]);
        let r = rows(&t, &costs(), &Outcome::Failed("vkCreateComputePipelines: out of memory".into()));
        assert_eq!(r.len(), 1);
        assert!(r[0].executable.is_empty() && r[0].counters.regs.is_none());
        assert_eq!((r[0].native_insts, r[0].status.as_str()), (Some(100), "vkCreateComputePipelines: out of memory"));
        let pair = target(&[("mesh", "m", "MS_A"), ("pixel", "p", "PS_B")]);
        let r = rows(&pair, &costs(), &Outcome::Failed("x".into()));
        assert_eq!((r[0].native_insts, r[0].spirv_insts), (Some(150), Some(1200)), "a pair's row adds its stages up");
        let none = rows(&t, &costs(), &Outcome::Measured(vec![], vec!["statistics refused"]));
        assert_eq!(none[0].status, "statistics refused");
    }

    #[test]
    fn a_second_run_replaces_only_its_pipelines() {
        let a = Row { pipeline: "a".into(), status: "old".into(), ..Row::default() };
        let b = Row { pipeline: "b".into(), ..Row::default() };
        let a2 = Row { pipeline: "a".into(), status: "new".into(), ..Row::default() };
        let merged = merge(vec![a, b], &[a2]);
        assert_eq!(merged.iter().map(|r| (r.pipeline.as_str(), r.status.as_str())).collect::<Vec<_>>(), [("b", ""), ("a", "new")]);
    }

    #[test]
    fn json_carries_nulls_for_what_the_driver_left_out() {
        let r = Row { pipeline: "a".into(), counters: Counters { regs: Some(7), ..Counters::default() }, ..Row::default() };
        let v = row_json(&r);
        assert_eq!((v["regs"].as_u64(), v["shared_bytes"].is_null()), (Some(7), true));
    }

    #[test]
    fn the_execution_model_names_the_stage() {
        // magic, version, generator, bound, schema, then OpEntryPoint GLCompute %1 "m".
        let w: [u32; 10] = [0x0723_0203, 0x0001_0600, 0, 3, 0, (4 << 16) | 15, 5, 1, 0x6d, (1 << 16) | 0xffff];
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(execution_model(&bytes), Some(5));
        assert_eq!(kind_of_model(5365), "mesh");
        assert_eq!(execution_model(&bytes[..16]), None);
    }
}
