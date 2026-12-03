//! Why containers were refused, counted by the reason.
//!
//! `--strict` fails on a count, and a count says nothing about what to do
//! next. This is the same tally keyed by the instruction that stopped each
//! container (or the validator's message), so the report is a work list: the
//! first line is the job, and the next one is what remains after it.
//!
//! One process-global map rather than a per-run one, because the walk
//! translates on a pool and the caller reads the result once, after it: a
//! counter threaded through every worker would be a parameter through four
//! layers for a number read at the end.
//!
//! It is not part of the cache key: a tally changes no module, so a run that
//! only adds tallies still serves the translations the last one stored.

use std::collections::BTreeMap;

use parking_lot::Mutex;

static GAPS: Mutex<Option<BTreeMap<String, usize>>> = Mutex::new(None);

/// Counts one emitter failure, keyed by the instruction (or the validator's
/// message) rather than by the whole sentence, so 22,000 refusals for one
/// missing instruction are one line.
pub fn note(error: &victory_spirv_emit::Error) {
    match error {
        victory_spirv_emit::Error::Unsupported { what, .. } => record(what),
        victory_spirv_emit::Error::Invalid(why) => record(&format!("spirv-val: {why}")),
        victory_spirv_emit::Error::Shader(e) => record(&shader_reason(e)),
    }
}

/// The key for a failure from a stage before the emitter.
pub fn shader_reason(error: &victory_shader::ShaderError) -> String {
    match error {
        victory_shader::ShaderError::Unsupported { what, .. } => what.to_string(),
        other => other.to_string(),
    }
}

/// Counts one refusal reason.
pub fn record(reason: &str) {
    let mut gaps = GAPS.lock();
    *gaps
        .get_or_insert_with(BTreeMap::new)
        .entry(reason.to_owned())
        .or_default() += 1;
}

/// Every reason recorded so far, most frequent first.
///
/// Equal counts break by name, so two runs over the same corpus print the same
/// order and a diff of two reports is meaningful.
pub fn ranked() -> Vec<(String, usize)> {
    let gaps = GAPS.lock();
    let mut all: Vec<(String, usize)> = gaps
        .iter()
        .flat_map(|map| map.iter().map(|(k, n)| (k.clone(), *n)))
        .collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all
}
