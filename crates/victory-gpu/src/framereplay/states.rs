//! `victory replay --inspect --states <needle>`: what each draw of the matching pipelines does to the
//! colour attachments — blend equation, write mask and constants per target, as the dynamic state
//! stood at the draw — and its depth state. Equal states are counted together.

use std::collections::{BTreeMap, HashMap};

use ash::vk;
use victory_vulkan::capture::{CmdRec, cmd::DynRec};

#[derive(Clone, Default)]
struct State {
    enable: BTreeMap<u32, bool>,
    equations: BTreeMap<u32, [i32; 6]>,
    masks: BTreeMap<u32, u32>,
    constants: [f32; 4],
    depth: (bool, bool, i32),
    /// Constant, clamp, slope.
    bias: Option<[f32; 3]>,
}

impl State {
    fn set(&mut self, rec: &DynRec) {
        match rec {
            DynRec::BlendEnable { first, enable } => self.enable.extend((*first..).zip(enable.iter().copied())),
            DynRec::BlendEquation { first, equations } => self.equations.extend((*first..).zip(equations.iter().copied())),
            DynRec::WriteMask { first, masks } => self.masks.extend((*first..).zip(masks.iter().copied())),
            DynRec::BlendConstants(c) => self.constants = *c,
            DynRec::DepthTest(on) => self.depth.0 = *on,
            DynRec::DepthWrite(on) => self.depth.1 = *on,
            DynRec::DepthCompare(op) => self.depth.2 = *op,
            DynRec::DepthBias(bits) => self.bias = Some(bits.map(f32::from_bits)),
            DynRec::DepthBiasEnable(false) => self.bias = None,
            _ => {}
        }
    }

    fn describe(&self, targets: u32) -> String {
        let one = |t: u32| {
            let mask: String = "RGBA".chars().enumerate().filter(|(i, _)| self.masks.get(&t).is_none_or(|m| m >> i & 1 == 1)).map(|(_, c)| c).collect();
            let mask = if mask.is_empty() { "-".into() } else { mask };
            let blend = match (self.enable.get(&t), self.equations.get(&t)) {
                (Some(true), Some(e)) => {
                    let f = |n: i32| format!("{:?}", vk::BlendFactor::from_raw(n));
                    let op = |n: i32| format!("{:?}", vk::BlendOp::from_raw(n));
                    format!("{},{},{} a {},{},{}", f(e[0]), f(e[1]), op(e[2]), f(e[3]), f(e[4]), op(e[5]))
                }
                (Some(true), None) => "blend without an equation".into(),
                _ => "opaque".into(),
            };
            format!("    rt{t} {mask:<4} {blend}\n")
        };
        let (test, write, op) = self.depth;
        (0..targets).map(one).collect::<String>()
            + &format!("    constants {:?}, depth test {test} write {write} {:?}{}\n", self.constants, vk::CompareOp::from_raw(op), self.bias.map_or_else(String::new, |b| format!(", bias (constant, clamp, slope) {b:?}")))
    }
}

fn collect(subs: &[Vec<CmdRec>], labels: &HashMap<u64, String>, needle: &str) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for sub in subs {
        let (mut state, mut targets, mut bound) = (State::default(), 0, 0);
        for c in sub {
            match c {
                CmdRec::BeginTarget { color, .. } => targets = color.len() as u32,
                CmdRec::EndRendering => targets = 0,
                CmdRec::BindPipeline { compute: false, pipeline, .. } => bound = *pipeline,
                CmdRec::Dynamic(rec) => state.set(rec),
                c if super::passes::is_draw(c) => {
                    if let Some(label) = labels.get(&bound).filter(|l| l.contains(needle)) {
                        *out.entry(format!("{label}\n{}", state.describe(targets))).or_default() += 1;
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// The `--states` report.
pub fn report(path: &std::path::Path, needle: &str) -> Result<String, String> {
    let open = super::open(path)?;
    let labels: HashMap<u64, String> = open.meta.pipelines.iter().map(|p| (p.handle, p.label.clone())).collect();
    let found = collect(&open.submissions, &labels, needle);
    if found.is_empty() {
        return Ok(format!("states: no draw of a pipeline named {needle:?}\n"));
    }
    Ok(found.iter().map(|(state, n)| format!("{n} draws: {state}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_shows_the_state_set_before_it() {
        let mesh = CmdRec::DrawMeshTasks { x: 1, y: 1, z: 1 };
        let subs = vec![vec![
            CmdRec::BeginTarget { color: vec![(7, 0, 0), (8, 0, 0)], depth: None, extent: [8, 8], clear: [0.0; 4] },
            CmdRec::BindPipeline { compute: false, pipeline: 1, layout: 1 },
            CmdRec::Dynamic(DynRec::BlendEnable { first: 0, enable: vec![true, false] }),
            CmdRec::Dynamic(DynRec::BlendEquation { first: 0, equations: vec![[6, 7, 0, 0, 1, 0]] }),
            CmdRec::Dynamic(DynRec::WriteMask { first: 0, masks: vec![7, 15] }),
            mesh.clone(),
            mesh.clone(),
            CmdRec::BindPipeline { compute: false, pipeline: 2, layout: 1 },
            mesh,
        ]];
        let labels = HashMap::from([(1, "pixel:abc(PS_X)".to_owned()), (2, "pixel:def(PS_Y)".to_owned())]);
        let found = collect(&subs, &labels, "abc");
        let (text, n) = found.iter().next().expect("one state");
        assert_eq!((found.len(), *n), (1, 2));
        assert!(text.contains("rt0 RGB  SRC_ALPHA,ONE_MINUS_SRC_ALPHA,ADD a ZERO,ONE,ADD"), "{text}");
        assert!(text.contains("rt1 RGBA opaque"), "{text}");
    }
}
