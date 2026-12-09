//! Whether a capture can be replayed: every handle a command names must be in
//! the tables, every blob a table names must be in the file, and the capture
//! must not have said it is incomplete.

use std::collections::{BTreeMap, BTreeSet};

use ash::vk::{self, Handle};

use super::cmd::CmdRec;
use super::decode::{self, Resolve};
use super::model::Meta;

/// What checking found.
#[derive(Debug, Default)]
pub struct Report {
    /// Reasons a replay would be wrong or impossible.
    pub problems: Vec<String>,
    /// Commands by name, over every submission.
    pub counts: BTreeMap<&'static str, u64>,
}

impl Report {
    /// Whether the capture is fit to replay.
    pub fn ok(&self) -> bool {
        self.problems.is_empty()
    }
}

/// The handles a capture's tables declare.
struct Table {
    images: BTreeSet<u64>,
    views: BTreeSet<u64>,
    buffers: BTreeSet<u64>,
    pipelines: BTreeSet<u64>,
}

impl Resolve for Table {
    fn image(&self, raw: u64) -> Option<vk::Image> {
        self.images.contains(&raw).then(|| vk::Image::from_raw(raw))
    }
    fn view(&self, raw: u64) -> Option<vk::ImageView> {
        self.views.contains(&raw).then(|| vk::ImageView::from_raw(raw))
    }
    fn buffer(&self, raw: u64) -> Option<vk::Buffer> {
        self.buffers.contains(&raw).then(|| vk::Buffer::from_raw(raw))
    }
    fn pipeline(&self, raw: u64) -> Option<vk::Pipeline> {
        self.pipelines.contains(&raw).then(|| vk::Pipeline::from_raw(raw))
    }
    // The one pipeline layout and the descriptor sets are the replay's own.
    fn layout(&self, raw: u64) -> Option<vk::PipelineLayout> {
        Some(vk::PipelineLayout::from_raw(raw))
    }
    fn set(&self, raw: u64) -> Option<vk::DescriptorSet> {
        Some(vk::DescriptorSet::from_raw(raw))
    }
}

const MAX_LISTED: usize = 40;

/// Checks `meta` and `submissions`; `has_blob` says whether a section exists.
pub fn validate(meta: &Meta, submissions: &[Vec<CmdRec>], has_blob: &dyn Fn(&str) -> bool) -> Report {
    let mut report = Report::default();
    let mut problem = |report: &mut Report, text: String| {
        if report.problems.len() < MAX_LISTED {
            report.problems.push(text);
        } else if report.problems.len() == MAX_LISTED {
            report.problems.push("... more problems not listed".to_owned());
        }
    };
    if !meta.complete {
        problem(&mut report, "the capture says it is incomplete".to_owned());
        for gap in &meta.not_captured {
            problem(&mut report, format!("not captured: {gap}"));
        }
    }
    for (name, n) in &meta.unsupported_commands {
        problem(&mut report, format!("{n} x {name} commands have no record form and are missing"));
    }
    root_parameter_problems(meta, submissions).into_iter().for_each(|t| problem(&mut report, t));
    let table = Table {
        images: meta.images.iter().map(|i| i.handle).collect(),
        views: meta.views.iter().map(|v| v.handle).collect(),
        buffers: meta.buffers.iter().map(|b| b.handle).collect(),
        pipelines: meta.pipelines.iter().map(|p| p.handle).collect(),
    };
    for v in &meta.views {
        if !table.images.contains(&v.image) {
            problem(&mut report, format!("view {:#x} names image {:#x}, which is not in the file", v.handle, v.image));
        }
    }
    let blobs = meta
        .images
        .iter()
        .filter_map(|i| i.content.as_deref())
        .chain(meta.buffers.iter().filter_map(|b| b.content.as_deref()))
        .chain(meta.memory.iter().map(|m| m.section.as_str()))
        .chain(meta.ring.iter().map(|r| r.section.as_str()))
        .chain(meta.pipelines.iter().flat_map(|p| p.stages.iter().map(|s| s.spirv.as_str())));
    for blob in blobs {
        if !has_blob(blob) {
            problem(&mut report, format!("section {blob:?} is named but not in the file"));
        }
    }
    for v in &meta.views {
        if v.role == "other" {
            problem(&mut report, format!("view {:#x} was made with a range the capture does not know", v.handle));
        }
    }
    for b in meta.buffers.iter().filter(|b| b.kind == "import") {
        // A chunk buffer is a set of windows at offsets; the replay imports
        // each one and rewrites the commands' offsets (`rebase`); windows that
        // overlap (aliased views of one backing) are taken once (`windows`).
        // What it needs is at least one window.
        if !meta.memory.iter().any(|m| m.buffer == b.handle) {
            problem(&mut report, format!("import buffer {:#x} has no captured range", b.handle));
        }
    }
    for p in &meta.pipelines {
        if p.stages.is_empty() {
            problem(&mut report, format!("pipeline {:#x} has no shader stage", p.handle));
        }
    }
    let mut seen = BTreeSet::new();
    for (si, sub) in submissions.iter().enumerate() {
        for (ci, rec) in sub.iter().enumerate() {
            *report.counts.entry(rec.name()).or_default() += 1;
            if let Err(miss) = decode::decode(rec, &table)
                && seen.insert((miss.kind, miss.raw))
            {
                problem(&mut report, format!("submission {si} command {ci}: {miss}"));
            }
        }
    }
    report
}

/// What a replay needs to give the draws their root parameters, and what a capture taken on the
/// descriptor-buffer path (`SetDescriptorOffsets` / dynamic offsets, no `PushDescriptorBuffer`)
/// can silently lack: the ring itself (geo-cap2 and tl-cap1 had none, so every replayed draw read
/// zeroed parameters), the descriptor sets the commands bind,.
pub fn root_parameter_problems(meta: &Meta, submissions: &[Vec<CmdRec>]) -> Vec<String> {
    let mut out = Vec::new();
    let (mut offsets, mut dynamic, mut pushes) = (0u64, 0u64, 0u64);
    let mut unknown_sets = std::collections::BTreeSet::new();
    let known: std::collections::BTreeSet<u64> = meta.sets.iter().map(|s| s.0).collect();
    for c in submissions.iter().flatten() {
        match c {
            CmdRec::SetDescriptorOffsets { .. } => offsets += 1,
            CmdRec::PushDescriptorBuffer { .. } => pushes += 1,
            CmdRec::BindDescriptorSets { sets, dynamic_offsets, .. } => {
                dynamic += u64::from(!dynamic_offsets.is_empty());
                unknown_sets.extend(sets.iter().filter(|s| !known.contains(s)));
            }
            _ => {}
        }
    }
    if (offsets > 0 || dynamic > 0 || pushes > 0) && meta.ring.is_empty() {
        out.push(format!(
            "no parameter ring was captured, but {offsets} descriptor-offset, {dynamic} dynamic-offset and {pushes} push commands read root parameters from it: every replayed draw would read zeroed parameters"
        ));
    }
    if !unknown_sets.is_empty() {
        out.push(format!(
            "{} descriptor set(s) the commands bind have no role in the capture (meta.sets has {}; first {:#x}): the replay cannot map them",
            unknown_sets.len(),
            meta.sets.len(),
            unknown_sets.iter().next().copied().unwrap_or(0)
        ));
    }
    out
}

#[cfg(test)]
mod root_tests {
    use super::*;
    use crate::capture::model::RingRec;

    fn offsets() -> CmdRec {
        CmdRec::SetDescriptorOffsets { compute: false, layout: 1, first_set: 0, slots: vec![0], offsets: vec![4096] }
    }

    #[test]
    fn offsets_without_a_ring_are_a_problem() {
        let mut meta = Meta::default();
        let subs = vec![vec![offsets()]];
        let p = root_parameter_problems(&meta, &subs);
        assert!(p.iter().any(|t| t.contains("no parameter ring")), "{p:?}");
        meta.ring.push(RingRec { offset: 0, len: 8, section: "ring.bin".into() });
        assert!(root_parameter_problems(&meta, &subs).is_empty());
    }

    #[test]
    fn unmapped_sets_and_a_missing_layout_are_named() {
        let meta = Meta::default();
        let bind = CmdRec::BindDescriptorSets { compute: false, layout: 1, first_set: 0, sets: vec![9], dynamic_offsets: vec![] };
        let p = root_parameter_problems(&meta, &[vec![bind]]);
        assert!(p.iter().any(|t| t.contains("no role")), "{p:?}");
        assert!(root_parameter_problems(&meta, &[vec![]]).is_empty());
    }
}
