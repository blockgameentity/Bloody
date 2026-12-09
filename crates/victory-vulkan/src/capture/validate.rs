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
        let ranges: Vec<_> = meta.memory.iter().filter(|m| m.buffer == b.handle).collect();
        if ranges.len() != 1 || ranges[0].buffer_offset != 0 {
            problem(
                &mut report,
                format!(
                    "import buffer {:#x} is {} captured range(s); a replay needs exactly one starting at its byte 0",
                    b.handle,
                    ranges.len()
                ),
            );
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
