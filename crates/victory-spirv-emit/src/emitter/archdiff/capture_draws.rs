//! `ARCHDIFF_DRAWS_OF=<hash>[,<hash>...]`: every draw of a capture whose pipeline holds one of
//! the shader hashes, with the pass it is in (attachments, extent), the dynamic state in force
//! (depth/stencil/viewport/scissor/blend) and the draw's parameters (an indirect draw's four
//! argument words as the capture kept them). How the tiled-lighting draws (`VS_TiledLighting` +
//! `TL_PS_*`) are set up, without a device.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_DRAWS_OF=606e9beec814e224 cargo nextest run -p
//! victory-spirv-emit capture_draws_of --run-ignored all --no-capture`. `ARCHDIFF_DRAWS_MAX` caps
//! the draws printed with full state (default 8; every draw still gets its one-line form).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;

use victory_vulkan::capture::model::{PipelineRec, memory_section};
use victory_vulkan::capture::{CmdRec, Opened};

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_DRAWS_OF"]
fn capture_draws_of() {
    let (Ok(path), Ok(want)) = (
        std::env::var("ARCHDIFF_CAPTURE"),
        std::env::var("ARCHDIFF_DRAWS_OF"),
    ) else {
        return;
    };
    let want: Vec<String> = want
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let max: usize = std::env::var("ARCHDIFF_DRAWS_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let subs = std::mem::take(&mut open.submissions);
    let mut cache: HashMap<String, Vec<u8>> = HashMap::new();
    let pipes: HashMap<u64, &PipelineRec> = meta.pipelines.iter().map(|p| (p.handle, p)).collect();
    let mut shown = 0usize;
    let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for (si, sub) in subs.iter().enumerate() {
        let mut pass = String::new();
        let mut state: BTreeMap<String, String> = BTreeMap::new();
        let mut pipe: Option<u64> = None;
        let mut cpipe: Option<u64> = None;
        for (ci, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BeginTarget {
                    color,
                    depth,
                    extent,
                    ..
                } => {
                    pass = format!("#{ci} colour {color:x?} depth {depth:x?} extent {extent:?}");
                }
                CmdRec::EndRendering => pass.clear(),
                CmdRec::BindPipeline {
                    compute: false,
                    pipeline,
                    ..
                } => pipe = Some(*pipeline),
                CmdRec::BindPipeline {
                    compute: true,
                    pipeline,
                    ..
                } => cpipe = Some(*pipeline),
                CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. } => {
                    let Some(p) = cpipe.and_then(|h| pipes.get(&h)) else {
                        continue;
                    };
                    if matches(p, &want) {
                        let args = if let CmdRec::DispatchIndirect { buffer, offset } = c {
                            args_at(&mut open, &mut cache, *buffer, *offset)
                        } else {
                            None
                        };
                        println!("sub {si} cmd {ci} {c:x?} args {args:?} {}", p.label);
                    }
                }
                CmdRec::SetViewport(v) => {
                    state.insert("viewport".into(), format!("{v:?}"));
                }
                CmdRec::SetScissor(v) => {
                    state.insert("scissor".into(), format!("{v:?}"));
                }
                CmdRec::SetStencilReference(v) => {
                    state.insert("stencil_ref".into(), format!("{v:#x}"));
                }
                CmdRec::Dynamic(d) => {
                    let t = format!("{d:?}");
                    let key = t.split(['(', ' ', '{']).next().unwrap_or("").to_owned();
                    state.insert(key, t);
                }
                _ if c.name().starts_with("draw") || c.name().starts_with("multi_draw") => {
                    let Some(p) = pipe.and_then(|h| pipes.get(&h)) else {
                        // A draw under a pipeline the capture does not know (or none): counted
                        // per pass, so a pass whose programs are still compiling shows it.
                        *by_kind
                            .entry(format!(
                                "sub {si} {} pipeline {:#x} not in the capture",
                                c.name(),
                                pipe.unwrap_or(0)
                            ))
                            .or_default() += 1;
                        continue;
                    };
                    if !matches(p, &want) {
                        continue;
                    }
                    let stages: Vec<String> = p
                        .stages
                        .iter()
                        .map(|s| format!("{}:{}", s.stage, s.hash))
                        .collect();
                    *by_kind
                        .entry(format!("{} topo {}", c.name(), p.topology))
                        .or_default() += 1;
                    if let CmdRec::DrawIndirect { buffer, offset, .. }
                    | CmdRec::DrawIndirectCount { buffer, offset, .. } = c
                    {
                        let args = args_at(&mut open, &mut cache, *buffer, *offset);
                        println!(
                            "sub {si} cmd {ci} {} args {args:?} [{}]",
                            c.name(),
                            stages.join(" ")
                        );
                    }
                    if shown < max {
                        shown += 1;
                        println!("sub {si} cmd {ci} {c:x?}");
                        // `PipelineRec::{color_formats, depth_format}` are not filled by
                        // the recorder yet (every pipeline reads `[]`/`None`): not shown.
                        println!(
                            "  pipeline {:#x} topo {} [{}] {}",
                            p.handle,
                            p.topology,
                            stages.join(" "),
                            p.label
                        );
                        println!("  pipeline state {}", p.state);
                        println!("  pass {pass}");
                        for (k, v) in &state {
                            println!("    {k}: {v}");
                        }
                    }
                }
                _ => {}
            }
        }
    }
    println!("draws by kind: {by_kind:?}");
}

/// The four words at `offset` of a captured buffer (an import read through the title memory the
/// capture kept: the bytes as the frame ended unless a kept-at-submission span covers them).
fn args_at(
    open: &mut Opened<File>,
    cache: &mut HashMap<String, Vec<u8>>,
    buffer: u64,
    offset: u64,
) -> Option<[u32; 4]> {
    let meta = &open.meta;
    let b = meta.buffers.iter().find(|b| b.handle == buffer)?;
    let (name, at) = if let Some(name) = &b.content {
        (name.clone(), offset as usize)
    } else {
        let addr = b.guest_base? + offset;
        let m = meta
            .memory
            .iter()
            .find(|m| m.base <= addr && addr + 16 <= m.base + m.len)?;
        (memory_section(m.base), (addr - m.base) as usize)
    };
    if !cache.contains_key(&name) {
        let bytes = open.blob(&name).ok()?;
        cache.insert(name.clone(), bytes);
    }
    let w = cache.get(&name)?.get(at..at + 16)?;
    Some(std::array::from_fn(|i| {
        u32::from_le_bytes(w[i * 4..i * 4 + 4].try_into().unwrap())
    }))
}

/// A pipeline holds one of the wanted shader hashes, or its label (shader names) contains one
/// of the wanted words (`TL_PS`, `VS_TiledLighting`), case ignored.
fn matches(p: &PipelineRec, want: &[String]) -> bool {
    let label = p.label.to_ascii_lowercase();
    want.iter().any(|w| {
        label.contains(w.as_str())
            || p.stages
                .iter()
                .any(|s| s.hash.to_ascii_lowercase().contains(w.as_str()))
    })
}
