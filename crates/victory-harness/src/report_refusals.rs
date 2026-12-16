//! Refusals can precede the last 2,000 lines by minutes. Keep a bounded set
//! from the full log, with pipeline stage hashes ahead of anonymous diagnostics.
//! Count log events as before: a driver warning and a pipeline warning can
//! describe the same failure, and concurrent translation precludes pairing them.

use super::strip_ansi;

#[derive(Default)]
pub struct Refusals {
    pub total: u64,
    pipelines: Vec<String>,
    translations: Vec<String>,
}

impl Refusals {
    pub fn from_run(log: &str, tail: &std::collections::VecDeque<String>) -> Self {
        if log.is_empty() { Self::parse(tail.iter().map(String::as_str)) } else { Self::parse(log.lines()) }
    }

    pub fn parse(lines: impl Iterator<Item = impl AsRef<str>>) -> Self {
        const PIPE: &str = "no Vulkan pipeline for a title";
        const TRANSLATE: &str = "not translated:";
        let mut out = Self::default();
        for raw in lines {
            let raw = raw.as_ref();
            if !raw.contains(PIPE) && !raw.contains(TRANSLATE) {
                continue;
            }
            let line = strip_ansi(raw);
            let (examples, reason) = if let Some((_, rest)) = line.split_once(PIPE) {
                (&mut out.pipelines, rest.strip_prefix(" pipeline ").unwrap_or(rest))
            } else if let Some((_, rest)) = line.split_once(TRANSLATE) {
                (&mut out.translations, rest)
            } else {
                continue;
            };
            out.total += 1;
            if examples.len() < 5 {
                let text: String = reason.trim().chars().take(400).collect();
                if !text.is_empty() && !examples.contains(&text) {
                    examples.push(text);
                }
            }
        }
        out
    }

    pub fn examples(&self) -> Vec<String> {
        self.pipelines.iter().chain(&self.translations).take(5).cloned().collect()
    }

    pub fn lines(&self) -> Vec<String> {
        self.examples().into_iter().map(|s| format!("  refused     {s}")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Report;

    #[test]
    fn early_refusals_keep_hashes_and_reasons_after_the_tail_rolls_over() {
        let early = "WARN victory_spirv_emit::driver: not translated: GFX10 code at 0x32c: v_readlane_b32 of lane 63 stage=Cs code=2880";
        let pipeline = "WARN victory_gpu::pipeline::vulkan: no Vulkan pipeline for a title pipeline \x1b[32mstages\x1b[0m=[compute ff50dc44dd404070] why=\"compute ff50dc44dd404070 does not translate: v_readlane_b32\"";
        let mut report = Report::empty_for_tests();
        report.refusals = Refusals::parse([early, early, pipeline, "INFO finished refused=1"].into_iter());
        report.tail.push_back("frame presented".into());
        let lines = report.header_lines(false);
        let examples: Vec<_> = lines.iter().filter(|l| l.contains("  refused     ")).collect();
        assert_eq!(examples.len(), 2);
        assert!(examples[0].contains("stages=[compute ff50dc44dd404070]"));
        assert!(examples[1].contains("lane 63"));
        let json: serde_json::Value = serde_json::from_str(&report.json(&lines, &[], &[])).unwrap();
        assert_eq!(json["shader_refusals"], 3);
        assert_eq!(json["shader_refusal_examples"][0], report.refusals.examples()[0]);
    }

    #[test]
    fn absent_log_uses_the_tail_once() {
        let tail = ["not translated: no form".to_owned()].into();
        assert_eq!(Refusals::from_run("", &tail).total, 1);
        assert_eq!(Refusals::from_run("not translated: no form", &tail).total, 1);
    }

    #[test]
    fn examples_are_bounded_and_do_not_displace_pipeline_hashes() {
        let mut lines: Vec<_> = (0..20).map(|i| format!("not translated: {i} {}", "λ".repeat(900))).collect();
        lines.push("no Vulkan pipeline for a title pipeline stages=[mesh 0123456789abcdef] why=invalid".into());
        let r = Refusals::parse(lines.iter().map(String::as_str));
        assert_eq!(r.total, 21);
        assert_eq!(r.examples().len(), 5);
        assert!(r.examples()[0].contains("mesh 0123456789abcdef"));
        assert!(r.examples().iter().all(|s| s.chars().count() <= 400));
    }
}
