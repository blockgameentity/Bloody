//! Shaders for a replay: the capture's SPIR-V is already translated, so the
//! emitter probes (`VICTORY_FRAGMENT_TEST`, `VICTORY_VERTEX_TEST`, ...) that
//! act at translation time would do nothing. `--retranslate <shaders.rpf>`
//! finds the containers of the captured stages by hash and translates them
//! again under the replay's environment, `VICTORY_SPIRV_OVERRIDE` then still
//! wins over the result. Vertex stages are left alone unless asked for (a run
//! retypes their integer attributes after translating; a replay does not).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

/// The 16-digit form of a stage hash, as `names::hash16` writes it.
pub(crate) fn key(hash: &str) -> &str {
    hash.get(..16).unwrap_or(hash)
}

/// Containers of the wanted hashes (16-digit keys) found in `rpf`.
pub(crate) fn containers(rpf: &Path, wanted: &HashSet<String>) -> Result<HashMap<String, Vec<u8>>, String> {
    let data = std::fs::read(rpf).map_err(|e| format!("--retranslate {}: {e}", rpf.display()))?;
    let found: HashMap<String, Vec<u8>> = victory_shaders::sources::sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let k = victory_shaders::names::hash16(&bytes);
            wanted.contains(&k).then(|| (k, bytes.into_owned()))
        })
        .collect();
    Ok(found)
}

/// One container translated under the current environment.
pub(crate) fn translate(hash16: &str, container: &[u8]) -> Result<Vec<u8>, String> {
    victory_shader::emit::with_program(hash16, || victory_spirv_emit::translate(container))
        .map(|t| t.spirv)
        .map_err(|e| e.to_string())
}

/// Which stages are translated again: the names of `StageRec::stage`.
pub(crate) fn stage_wanted(stages: &[String], stage: &str) -> bool {
    stages.iter().any(|s| s == stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_sixteen_digits_and_stages_are_exact() {
        let _serial = crate::test_serial::lock();
        assert_eq!(key("0123456789abcdef0123456789abcdef"), "0123456789abcdef");
        assert_eq!(key("abc"), "abc");
        let s = vec!["pixel".to_owned(), "compute".to_owned()];
        assert!(stage_wanted(&s, "pixel") && !stage_wanted(&s, "vertex") && !stage_wanted(&s, "rect"));
    }

    #[test]
    fn without_an_archive_or_override_the_capture_is_kept() {
        let _serial = crate::test_serial::lock();
        let mut swap = Swap::new(None, &["pixel".into()], &[]).unwrap();
        assert_eq!(swap.apply("pixel", "", &[1, 2]), [1, 2]);
        assert_eq!(swap.apply("pixel", "00112233445566778899", &[3; 8]), [3; 8]);
        assert_eq!((swap.retranslated, swap.overridden), (0, 0));
        assert!(swap.summary().contains("0 retranslated"));
    }

    #[test]
    fn a_missing_archive_is_a_named_error() {
        let _serial = crate::test_serial::lock();
        let e = containers(Path::new("/nonexistent/shaders.rpf"), &HashSet::new()).unwrap_err();
        assert!(e.contains("--retranslate") && e.contains("shaders.rpf"));
    }
}

/// What a replay changes in the captured shaders, and what it did.
#[derive(Default)]
pub(crate) struct Swap {
    containers: HashMap<String, Vec<u8>>,
    stages: Vec<String>,
    done: HashMap<(String, String), Vec<u8>>,
    pub retranslated: usize,
    pub overridden: usize,
    pub failed: Vec<String>,
    /// `VICTORY_SPIRV_OVERRIDE` is set: a replay where it matched nothing is reported.
    pub override_set: bool,
    /// Stages left as captured because their captured SPIR-V is over the size cap.
    pub too_big: usize,
    /// Stages left as captured because a hash list was given and does not name them.
    pub not_listed: usize,
}

/// `VICTORY_REPLAY_RETRANSLATE_MAX_KIB` (default 256): a stage whose captured SPIR-V is larger
/// keeps it. The giants (> 1 MiB) compile cold for minutes on the replay's thread while it holds
/// the GPU lock; `0` lifts the cap.
fn max_bytes() -> usize {
    std::env::var("VICTORY_REPLAY_RETRANSLATE_MAX_KIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).saturating_mul(1024)
}

/// `VICTORY_REPLAY_RETRANSLATE_ONLY=<hash,...>` (16-digit prefixes): only these are retranslated.
fn only() -> Option<HashSet<String>> {
    let v = std::env::var("VICTORY_REPLAY_RETRANSLATE_ONLY").ok().filter(|v| !v.is_empty())?;
    Some(v.split(',').map(|h| key(h.trim()).to_owned()).collect())
}

impl Swap {
    /// `wanted`: the `(stage, hash)` pairs of the capture; `rpf` and `stages` as the options say.
    pub(crate) fn new(rpf: Option<&Path>, stages: &[String], wanted: &[(String, String)]) -> Result<Swap, String> {
        let mut swap = Swap {
            stages: stages.to_vec(),
            override_set: std::env::var_os("VICTORY_SPIRV_OVERRIDE").is_some_and(|v| !v.is_empty()),
            ..Swap::default()
        };
        if let Some(rpf) = rpf {
            let keys: HashSet<String> =
                wanted.iter().filter(|(s, h)| stage_wanted(stages, s) && !h.is_empty()).map(|(_, h)| key(h).to_owned()).collect();
            swap.containers = containers(rpf, &keys)?;
            let missing = keys.iter().filter(|k| !swap.containers.contains_key(*k)).count();
            if missing > 0 {
                tracing::warn!(missing, "replay: stage hashes with no container in the archive keep their captured SPIR-V");
            }
        }
        Ok(swap)
    }

    /// The SPIR-V to build `stage`/`hash` from: retranslated when asked, then
    /// `VICTORY_SPIRV_OVERRIDE` over it; the capture's own otherwise.
    pub(crate) fn apply(&mut self, stage: &str, hash: &str, original: &[u8]) -> Vec<u8> {
        if hash.is_empty() {
            return original.to_vec();
        }
        if let Some(v) = self.done.get(&(stage.to_owned(), hash.to_owned())) {
            return v.clone();
        }
        let mut out = original.to_vec();
        let listed = only().is_none_or(|o| o.contains(key(hash)));
        let small = max_bytes() == 0 || original.len() <= max_bytes();
        if stage_wanted(&self.stages, stage) && self.containers.contains_key(key(hash)) {
            self.not_listed += usize::from(!listed);
            self.too_big += usize::from(listed && !small);
        }
        if stage_wanted(&self.stages, stage)
            && listed
            && small
            && let Some(container) = self.containers.get(key(hash))
        {
            match translate(key(hash), container) {
                Ok(spirv) => {
                    out = spirv;
                    self.retranslated += 1;
                }
                Err(e) => self.failed.push(format!("{stage} {hash}: {e}")),
            }
        }
        if let std::borrow::Cow::Owned(over) = crate::pipeline::spirv_override::apply(stage, hash, &out) {
            out = over;
            self.overridden += 1;
        }
        self.done.insert((stage.to_owned(), hash.to_owned()), out.clone());
        out
    }

    pub(crate) fn summary(&self) -> String {
        let mut s = format!("shaders: {} retranslated, {} overridden", self.retranslated, self.overridden);
        if self.too_big + self.not_listed > 0 {
            s += &format!(" ({} kept as captured: over VICTORY_REPLAY_RETRANSLATE_MAX_KIB; {} not in VICTORY_REPLAY_RETRANSLATE_ONLY)", self.too_big, self.not_listed);
        }
        if !self.failed.is_empty() {
            s += &format!(", {} failed to translate (captured SPIR-V kept): {}", self.failed.len(), self.failed.iter().take(3).cloned().collect::<Vec<_>>().join("; "));
        }
        if self.override_set && self.overridden == 0 {
            s += "; WARNING: VICTORY_SPIRV_OVERRIDE is set but no captured stage has a <stage>-<hash>.spv there";
        }
        s
    }
}
